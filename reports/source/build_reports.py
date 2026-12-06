"""Build the detailed report and the IEEE paper (.docx) from content.py.
Usage: python build_reports.py <figs_dir> <ieee_template.docx> <out_dir>"""
import copy, re, sys
from pathlib import Path
import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor, Emu
import content as C

def highlight_par(p, color="F47230", fill="FFF6F0"):
    pPr = p._p.get_or_add_pPr(); bdr = OxmlElement("w:pBdr")
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "12"); e.set(qn("w:space"), "4"); e.set(qn("w:color"), color); bdr.append(e)
    pPr.append(bdr); sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill); pPr.append(sh)


FIGS, TEMPLATE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(exist_ok=True)
TOK = re.compile(r"(\*\*.+?\*\*|\*.+?\*|`.+?`)")


def runs(par, text, size=None, font=None, base_bold=False, base_italic=False, color=None):
    for part in TOK.split(text):
        if not part:
            continue
        bold, ital, mono = base_bold, base_italic, False
        if part.startswith("**"): part, bold = part[2:-2], True
        elif part.startswith("`"): part, mono = part[1:-1], True
        elif part.startswith("*"): part, ital = part[1:-1], True
        r = par.add_run(part); r.bold = bold or None; r.italic = ital or None
        if mono: r.font.name = "Consolas"
        elif font: r.font.name = font
        if size: r.font.size = Pt(size)
        if color: r.font.color.rgb = RGBColor.from_string(color)
    return par


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor); tcPr.append(sh)


def table_borders(tbl, color="999999"):
    tblPr = tbl._tbl.tblPr; b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), color); b.append(e)
    tblPr.append(b)


def keep_next(par):
    par.paragraph_format.keep_with_next = True


class Writer:
    """Common logic; subclasses decide styles."""
    def __init__(self, mode):
        self.mode, self.h1n, self.h2n, self.fign, self.tabn = mode, 0, 0, 0, 0

    def build(self):
        self.num = {}; nf = nt = 0
        for kind, payload, mode in C.B:
            if mode not in ("both", self.mode): continue
            if kind == "fig": nf += 1; self.num["fig:" + payload["id"]] = f"Fig. {nf}"
            if kind == "tab": nt += 1; self.num["tab:" + payload["id"]] = f"Table {nt}" if self.mode == "full" else f"Table {self.roman(nt)}"
        for kind, payload, mode in C.B:
            if mode not in ("both", self.mode):
                continue
            if isinstance(payload, str): payload = self.sub(payload)
            elif isinstance(payload, list): payload = [self.sub(x) for x in payload]
            getattr(self, kind)(payload)

    def sub(self, t):
        return re.sub(r"\{((?:fig|tab):\w+)\}", lambda m: self.num[m.group(1)], t)

    def add_table(self, d, total_width, font_size, header_fill="E8EEF7"):
        self.tabn += 1
        cap = self.caption_par(f"Table {self.tabn}. " if self.mode == "full" else f"TABLE {self.roman(self.tabn)}\n", d["caption"], table=True)
        n = len(d["header"]); w = d["widths"]; scale = total_width / sum(w); w = [x * scale for x in w]
        t = self.doc.add_table(rows=1 + len(d["rows"]), cols=n); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
        table_borders(t)
        tblPr = t._tbl.tblPr
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
        tw = tblPr.find(qn("w:tblW"))
        if tw is None: tw = OxmlElement("w:tblW"); tblPr.append(tw)
        tw.set(qn("w:w"), str(int(total_width * 1440))); tw.set(qn("w:type"), "dxa")
        for gc, wi in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), w): gc.set(qn("w:w"), str(int(wi * 1440)))
        for i, row in enumerate([d["header"]] + d["rows"]):
            for j, val in enumerate(row):
                c = t.cell(i, j); c.width = Inches(w[j]); p = c.paragraphs[0]
                p.paragraph_format.space_before = Pt(1); p.paragraph_format.space_after = Pt(1)
                if self.mode == "ieee": p.style = self.st("Normal")
                runs(p, val, size=font_size, base_bold=(i == 0), font=self.font)
                if i == 0: shade(c, header_fill)
        self.after_table()
        return t

    @staticmethod
    def roman(n):
        return ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"][n - 1]


class Detailed(Writer):
    font = "Calibri"

    def __init__(self):
        super().__init__("full")
        self.doc = d = docx.Document()
        s = d.sections[0]; s.page_width, s.page_height = Inches(8.27), Inches(11.69)
        for m in ("left_margin", "right_margin"): setattr(s, m, Inches(1.0))
        s.top_margin = s.bottom_margin = Inches(0.9)
        st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.15
        for name, size, before, after in (("Heading 1", 16, 18, 8), ("Heading 2", 13, 12, 4), ("Title", 24, 0, 12)):
            h = d.styles[name]; h.font.name = "Calibri"; h.font.size = Pt(size); h.font.bold = True
            h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F); h.paragraph_format.space_before = Pt(before)
            h.paragraph_format.space_after = Pt(after); h.paragraph_format.keep_with_next = True
            rpr = h.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
            if rf is None: rf = OxmlElement("w:rFonts"); rpr.append(rf)
            for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"): rf.set(qn(a), "Calibri")
        self.footer()

    def footer(self):
        p = self.doc.sections[0].footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        runs(p, C.SHORT_TITLE + "  ·  page ", size=9, color="666666")
        r = p.add_run(); r.font.size = Pt(9)
        for t, txt in (("begin", None), (None, "PAGE"), ("end", None)):
            if t:
                f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), t); r._r.append(f)
            else:
                it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = txt; r._r.append(it)

    def title_page(self):
        d = self.doc
        for _ in range(3): d.add_paragraph()
        p = d.add_paragraph(style="Title"); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        runs(p, "Learning the Measurement for Entanglement Detection", size=24)
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        runs(p, "From learned linear combinations to trainable measurement settings under realistic quantum-device noise", size=14, color="444444", base_italic=True)
        for _ in range(3): d.add_paragraph()
        for line, sz, b in (("Final Project Report", 14, True), (C.COURSE, 12, False), ("", 11, False), (C.AUTHOR, 13, True),
                            ("M.Sc. (Hons.) Mathematics + B.E. Mathematics and Computing", 11, False), ("Supervisors: Prof. Ashutosh Bhatia and Prof. Yashvardhan Sharma", 11, False),
                            ("", 11, False), ("Department of Computer Science and Information Systems", 11, False),
                            ("Birla Institute of Technology and Science, Pilani, Pilani Campus", 11, False), ("December 2026", 11, False),
                            ("", 11, False), ("Code and results: " + C.REPO, 10, False)):
            p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(2)
            runs(p, line, size=sz, base_bold=b)
        d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        h = d.add_paragraph(style="Heading 1"); runs(h, "Abstract")
        runs(d.add_paragraph(), C.ABSTRACT).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p = d.add_paragraph(); runs(p, "**Keywords:** " + C.KEYWORDS)
        h = d.add_paragraph(style="Heading 1"); runs(h, "Contents")
        h1 = 0
        for kind, payload, mode in C.B:
            if mode == "ieee": continue
            if kind == "h1":
                h1 += 1; h2 = 0; p = d.add_paragraph(); p.paragraph_format.space_after = Pt(1); runs(p, f"**{h1}.  {payload}**")
            elif kind == "h2":
                h2 += 1; p = d.add_paragraph(); p.paragraph_format.left_indent = Inches(0.35); p.paragraph_format.space_after = Pt(0)
                runs(p, f"{h1}.{h2}  {payload}", size=10.5)
        p = d.add_paragraph(); runs(p, f"**{h1 + 1}.  References**")
        d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def h1(self, t):
        self.h1n += 1; self.h2n = 0; runs(self.doc.add_paragraph(style="Heading 1"), f"{self.h1n}.  {t}")

    def h2(self, t):
        self.h2n += 1; runs(self.doc.add_paragraph(style="Heading 2"), f"{self.h1n}.{self.h2n}  {t}")

    def p(self, t):
        runs(self.doc.add_paragraph(), t).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    def bul(self, items):
        for it in items:
            p = self.doc.add_paragraph(style="List Bullet"); runs(p, it); p.paragraph_format.space_after = Pt(3)

    def eq(self, t):
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; runs(p, t, size=10.5, font="Cambria Math", base_italic=True)

    def caption_par(self, label, text, table=False):
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(4 if table else 10)
        runs(p, f"**{label}**" + text, size=9.5, color="333333")
        if table: keep_next(p)
        return p

    def fig(self, d):
        self.fign += 1
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; keep_next(p)
        p.add_run().add_picture(str(FIGS / d["file"]), width=Inches(d["width"]))
        if d.get("highlight"): highlight_par(p)
        self.caption_par(f"Fig. {self.fign}. ", d["caption"])

    def tab(self, d):
        self.add_table(d, 6.25, 9)

    def after_table(self):
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def references(self):
        runs(self.doc.add_paragraph(style="Heading 1"), f"{self.h1n + 1}.  References")
        for i, r in enumerate(C.REFS, 1):
            p = self.doc.add_paragraph(); p.paragraph_format.left_indent = Inches(0.4); p.paragraph_format.first_line_indent = Inches(-0.4)
            p.paragraph_format.space_after = Pt(3); runs(p, f"[{i}]\t{r}", size=10)

    def save(self, path):
        self.title_page(); self.build(); self.references(); self.doc.save(path)


class IEEE(Writer):
    font = "Times New Roman"

    def st(self, name):
        return next(x for x in self.doc.styles if x.name == name)

    def __init__(self):
        super().__init__("ieee")
        self.doc = d = docx.Document(str(TEMPLATE))
        body = d.element.body
        sect_last = body[-1]                                    # final sectPr (2 columns)
        for el in list(body):
            if el is not sect_last: body.remove(el)
        # header text
        for sec in d.sections:
            for p in sec.header.paragraphs:
                for r in p.runs:
                    if "REPLACE THIS LINE" in r.text: r.text = C.SHORT_TITLE.upper() + " (BITS PILANI SOP REPORT, DECEMBER 2026)"
        # title section: one column, continuous break into the two-column body
        t = d.add_paragraph(style=self.st("Heading")); t.alignment = WD_ALIGN_PARAGRAPH.CENTER; runs(t, C.IEEE_TITLE, size=22)
        a = d.add_paragraph(style=self.st("Authors")); a.alignment = WD_ALIGN_PARAGRAPH.CENTER; runs(a, C.AUTHOR, size=11)
        af = d.add_paragraph(style=self.st("Authors")); af.alignment = WD_ALIGN_PARAGRAPH.CENTER
        runs(af, C.AFFIL + ". Code: " + C.REPO, size=9, base_italic=True)
        self.one_col_break(af)
        p = d.add_paragraph(style=self.st("Abstract")); runs(p, "Abstract", base_italic=True); runs(p, "—" + C.ABSTRACT)
        p = d.add_paragraph(style=self.st("IndexTerms")); runs(p, "Index Terms", base_italic=True); runs(p, "—" + C.KEYWORDS + ".")

    def one_col_break(self, last_par):
        """End a one-column section after last_par (continuous), the document's final section stays 2 columns."""
        pPr = last_par._p.get_or_add_pPr(); sp = OxmlElement("w:sectPr")
        final = self.doc.element.body[-1]
        for tag in ("w:pgSz", "w:pgMar"):
            e = final.find(qn(tag))
            if e is not None: sp.append(copy.deepcopy(e))
        cols = OxmlElement("w:cols"); cols.set(qn("w:num"), "1"); cols.set(qn("w:space"), "720"); sp.append(cols)
        hr = final.find(qn("w:headerReference"))
        if hr is not None: sp.insert(0, copy.deepcopy(hr))
        tp = OxmlElement("w:titlePg"); sp.append(tp) if final.find(qn("w:titlePg")) is not None else None
        pPr.append(sp)
        typ = OxmlElement("w:type"); typ.set(qn("w:val"), "continuous")
        fs = final.find(qn("w:type"))
        if fs is None: final.insert(0, typ)
        else: fs.set(qn("w:val"), "continuous")

    def h1(self, t):
        self.h1n += 1; runs(self.doc.add_paragraph(style=self.st("Heading 1")), t)

    def h2(self, t):
        runs(self.doc.add_paragraph(style=self.st("Heading 2")), t)

    def p(self, t):
        runs(self.doc.add_paragraph(style=self.st("Text")), t)

    def bul(self, items):
        for it in items:
            p = self.doc.add_paragraph(style=self.st("Text")); p.paragraph_format.left_indent = Inches(0.15)
            p.paragraph_format.first_line_indent = Inches(-0.12); runs(p, "• " + it)

    def eq(self, t):
        p = self.doc.add_paragraph(style=self.st("Equation")); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; runs(p, t, size=8, base_italic=True)

    def caption_par(self, label, text, table=False):
        if table:
            p = self.doc.add_paragraph(style=self.st("Table Title")); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; keep_next(p)
            lab, rest = label.split("\n")
            runs(p, lab); p.add_run().add_break(); runs(p, text)
        else:
            p = self.doc.add_paragraph(style=self.st("Figure Caption")); runs(p, label + text)
        return p

    def fig(self, d):
        self.fign += 1
        p = self.doc.add_paragraph(style=self.st("Text")); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.first_line_indent = 0; keep_next(p)
        p.add_run().add_picture(str(FIGS / d["file"]), width=Inches(d["iwidth"] - (0.15 if d.get("highlight") else 0)))
        if d.get("highlight"): highlight_par(p)
        self.caption_par(f"Fig. {self.fign}.  ", d["caption"])

    def tab(self, d):
        self.add_table(d, 3.45, 7, header_fill="EEEEEE")

    def after_table(self):
        self.doc.add_paragraph(style=self.st("Text")).paragraph_format.space_after = Pt(2)

    def references(self):
        h = self.doc.add_paragraph(style=self.st("Reference Head")); runs(h, "References")
        for i, r in enumerate(C.REFS, 1):
            p = self.doc.add_paragraph(style=self.st("References")); runs(p, r)

    def save(self, path):
        self.build(); self.references(); self.doc.save(path)


Detailed().save(OUT / "SOP_Final_Report_Detailed.docx")
IEEE().save(OUT / "SOP_Final_Report_IEEE.docx")
print("written", list(OUT.iterdir()))
