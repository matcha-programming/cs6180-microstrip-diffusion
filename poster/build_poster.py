"""Fill the course poster template (36 x 24 in) with the poster text and figures.

Usage: python build_poster.py TEMPLATE.pptx OUT.pptx
Needs python-pptx and Pillow. The template's three grey columns come from its slide layout; this
script keeps the title and author placeholders, removes the other placeholders and lays out its own
text boxes and pictures column by column. Text heights are measured with the Arial font metrics so
each column can be checked for overflow before rendering.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from PIL import ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
ARIAL = "/System/Library/Fonts/Supplemental/Arial.ttf"
ARIAL_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

INK, INK2 = RGBColor(0x19, 0x19, 0x19), RGBColor(0x55, 0x55, 0x55)
ACCENT = RGBColor(0xC8, 0x10, 0x2E)  # Northeastern red, used only for the poster number

COLUMNS_X = (1.96, 12.84, 23.72)  # grey rectangles of the layout
COLUMN_W, COLUMN_TOP, COLUMN_BOTTOM = 10.33, 6.62, 22.84
PAD = 0.42
INNER_W = COLUMN_W - 2 * PAD
LINE = 1.18  # line height as a multiple of the font size

BODY, CAPTION, HEAD, SUB = 20, 17, 32, 23

TITLE = "Microstrip Field Diffusion: when does a generative model beat regression, and what limits both?"
AUTHORS = "Haoran Lyu, Chang Chen  ·  Advisor: Jiaji Huang"
COURSE = "  ·  CS 6180 Foundations of Generative AI, Khoury College of Computer Sciences, Northeastern University"
POSTER_ID = "Poster #29"
REPO = "github.com/matcha-programming/cs6180-microstrip-diffusion"


# ------------------------------------------------------------------ text measurement
def runs_of(text):
    """Split '**bold** plain' markup into (text, bold) runs."""
    parts = re.split(r"(\*\*.+?\*\*)", text)
    return [(p[2:-2], True) if p.startswith("**") else (p, False) for p in parts if p]


def text_height(text, size, width, bold=False, indent=0.0):
    """Height in inches of a wrapped paragraph, using real Arial advance widths."""
    regular = ImageFont.truetype(ARIAL, size * 10)
    heavy = ImageFont.truetype(ARIAL_BOLD, size * 10)
    limit = (width - indent) * 72 * 10  # points * 10, matching the font size scale
    words = []
    for chunk, b in runs_of(text):
        for w in re.findall(r"\S+\s*", chunk):
            words.append((w, b or bold))
    lines, current = 1, 0.0
    for w, b in words:
        f = heavy if b else regular
        adv = f.getlength(w)
        if current + f.getlength(w.rstrip()) > limit and current > 0:
            lines += 1
            current = adv
        else:
            current += adv
    return lines * size * LINE / 72


# ------------------------------------------------------------------ shape helpers
def set_bullet(paragraph, indent):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent))))
    pPr.set("indent", str(-int(Inches(indent))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bu_font = pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"})
    bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
    pPr.append(bu_font)
    pPr.append(bu)


def no_bullet(paragraph):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", "0")
    pPr.set("indent", "0")
    pPr.append(pPr.makeelement(qn("a:buNone"), {}))


def add_runs(paragraph, text, size, color, bold=False, italic=False):
    for chunk, b in runs_of(text):
        r = paragraph.add_run()
        r.text = chunk
        f = r.font
        f.name, f.size, f.bold, f.italic = "Arial", Pt(size), b or bold, italic
        f.color.rgb = color


def textbox(slide, x, y, w, h, name):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.auto_size = None
    return tf


class Column:
    """Stacks blocks top to bottom inside one grey column and records the height used."""

    def __init__(self, slide, index):
        self.slide, self.x = slide, COLUMNS_X[index] + PAD
        self.y = COLUMN_TOP + 0.38
        self.index = index

    def gap(self, h):
        self.y += h

    def heading(self, text, size=HEAD, space_after=0.16):
        h = text_height(text, size, INNER_W, bold=True)
        tf = textbox(self.slide, self.x, self.y, INNER_W, h, f"Heading: {text}")
        p = tf.paragraphs[0]
        no_bullet(p)
        add_runs(p, text, size, INK, bold=True)
        self.y += h + space_after

    def sub(self, text):
        self.heading(text, size=SUB, space_after=0.1)

    def paragraphs(self, items, size=BODY, bullets=False, color=INK, italic=False, space=0.12, name="Text"):
        indent = 0.32 if bullets else 0.0
        heights = [text_height(t, size, INNER_W, indent=indent) for t in items]
        total = sum(heights) + space * (len(items) - 1)
        tf = textbox(self.slide, self.x, self.y, INNER_W, total, name)
        for i, t in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            set_bullet(p, indent) if bullets else no_bullet(p)
            p.line_spacing = LINE * 0.85  # PowerPoint multiple of single spacing (single = 1.2 x size)
            if i:
                p.space_before = Pt(space * 72)
            add_runs(p, t, size, color, italic=italic)
        self.y += total

    def caption(self, text):
        self.gap(0.08)
        self.paragraphs([text], size=CAPTION, color=INK2, name="Caption")

    def figure(self, name, width=INNER_W, alt=""):
        from PIL import Image
        png = FIG / f"{name}.png"
        w_px, h_px = Image.open(png).size
        h = width * h_px / w_px
        x = self.x + (INNER_W - width) / 2
        pic = self.slide.shapes.add_picture(str(png), Inches(x), Inches(self.y), Inches(width), Inches(h))
        pic.name = f"Figure {name}"
        pic._element.nvPicPr.cNvPr.set("descr", alt or name)
        self.y += h

    def text_and_figure(self, text, name, fig_frac=0.52, gap=0.2, alt="", size=BODY):
        """A paragraph on the left and a figure on the right, side by side."""
        from PIL import Image
        png = FIG / f"{name}.png"
        w_px, h_px = Image.open(png).size
        fw = INNER_W * fig_frac
        fh = fw * h_px / w_px
        tw = INNER_W - fw - gap
        th = text_height(text, size, tw)
        tf = textbox(self.slide, self.x, self.y, tw, th, "Text beside figure")
        p = tf.paragraphs[0]
        no_bullet(p)
        p.line_spacing = LINE * 0.85
        add_runs(p, text, size, INK)
        pic = self.slide.shapes.add_picture(str(png), Inches(self.x + tw + gap), Inches(self.y), Inches(fw), Inches(fh))
        pic.name = f"Figure {name}"
        pic._element.nvPicPr.cNvPr.set("descr", alt or name)
        self.y += max(th, fh)

    def report(self):
        free = COLUMN_BOTTOM - 0.3 - self.y
        print(f"column {self.index + 1}: bottom at {self.y:.2f} in, {free:+.2f} in free")
        return free


# ------------------------------------------------------------------ poster content
def build(template, out):
    prs = Presentation(template)
    slide = prs.slides[0]
    keep = {"Title 8", "Content Placeholder 9"}
    for shape in list(slide.shapes):
        if shape.name not in keep:
            shape._element.getparent().remove(shape._element)

    title = next(s for s in slide.shapes if s.name == "Title 8")
    tp = title.text_frame.paragraphs[0]
    for r in list(tp.runs)[1:]:
        r._r.getparent().remove(r._r)
    tp.runs[0].text = TITLE
    tp.runs[0].font.size = Pt(72)
    tp.runs[0].font.bold = True
    tp.runs[0].font.name = "Arial"
    title.left, title.top, title.width, title.height = Inches(1.96), Inches(0.75), Inches(32.1), Inches(2.9)

    authors = next(s for s in slide.shapes if s.name == "Content Placeholder 9")
    ap = authors.text_frame.paragraphs[0]
    for r in list(ap.runs)[1:]:
        r._r.getparent().remove(r._r)
    ap.runs[0].text = AUTHORS
    ap.runs[0].font.size = Pt(34)
    ap.runs[0].font.name = "Arial"
    authors.left, authors.top, authors.width, authors.height = Inches(1.96), Inches(3.75), Inches(23.6), Inches(0.8)
    # poster number, right after the author line
    tf = textbox(slide, 2.08, 4.62, 23.4, 0.6, "Poster number and course")
    p = tf.paragraphs[0]
    no_bullet(p)
    add_runs(p, POSTER_ID, 28, ACCENT, bold=True)
    add_runs(p, COURSE, 28, INK)

    # ---------------- column 1: background, problem, approach
    c = Column(slide, 0)
    c.heading("BACKGROUND")
    c.text_and_figure("A microstrip is a copper trace on a dielectric board above a ground plane. From four "
                      "design numbers (h, w/h, t, εr) we predict the electric field (Ey, Ez) on a 64 × 128 grid. "
                      "The trace is centred, so the true field is mirror-symmetric: Ey is odd and Ez even in y.",
                      "0_task", fig_frac=0.56,
                      alt="Microstrip cross-section with the four inputs, and one stored Ey and Ez field")
    c.gap(0.12)
    c.paragraphs(["**Data:** 9,789 solver designs: 7,048 train, 881 validation, 881 test (in range), 979 extrapolation "
                  "(outside the training range). **Metric:** relative L2 error, averaged over designs."])
    c.gap(0.3)
    c.heading("PROBLEM STATEMENT")
    c.paragraphs(["Does a generative model (diffusion, flow matching) beat regression on a deterministic field? "
                  "How close does an operator network (DeepONet) come under the same protocol? And what limits the "
                  "error that every model reaches?"])
    c.gap(0.3)
    c.heading("APPROACHES")
    c.figure("5_architectures", alt="Architecture diagrams of the U-Net, the residual diffusion and flow models, "
             "and the DeepONet")
    c.gap(0.1)
    c.paragraphs(["**DeepONet trunks:** plain (y, z), Fourier, geometry features or POD modes. **Built-in symmetry:** "
                  "u ← (u + Mu)/2, where M flips y and negates Ey."])
    c.gap(0.1)
    c.paragraphs(["One protocol for all: 220,500 AdamW updates, warmup + cosine, EMA. Checkpoints chosen on validation "
                  "only; held-out splits scored once, over 3 training seeds."],
                 size=CAPTION, color=INK2)
    free = [c.report()]

    # ---------------- column 2: which model wins, symmetry
    c = Column(slide, 1)
    c.heading("RESULTS")
    c.sub("1 · Which model wins?")
    c.figure("1_model_comparison", alt="Dot plot of test and extrapolation error for eight models")
    c.caption("Mean over 3 training seeds. One training protocol brings every family to 2.5–2.9% on test.")
    c.gap(0.12)
    c.paragraphs(["**Protocol and capacity matter most:** the 4R U-Net drops from 2.87% to 2.54%; DeepONets with "
                  "≥ 0.5M parameters reach 2.7% (first 67K DeepONet: 5.76%).",
                  "**Generative ≈ regression + sampling noise** on test: K-draw error ≈ a + b/K, a = regression "
                  "error. Eight draws only close the gap, at ~60 × the cost.",
                  "**The exception is extrapolation:** flow matching on 4R is the best extrapolator (0.52%)."],
                 bullets=True)
    c.gap(0.3)
    c.sub("2 · Building in the mirror symmetry")
    c.figure("2_symmetry_pairs", width=INNER_W * .93, alt="Paired seeds with and without built-in symmetry")
    c.caption("Same network with and without built-in symmetry, paired by seed. On extrapolation DeepONet improves "
              "by 25% and the U-Net by 5%; test error does not change.")
    free.append(c.report())

    # ---------------- column 3: data efficiency, floor, conclusions, references
    c = Column(slide, 2)
    c.sub("3 · Symmetry is worth about 2 × the data")
    c.figure("3_data_efficiency", width=INNER_W * .8, alt="Error against share of training data")
    c.caption("Nested subsets, same 220,500 updates. Symmetric DeepONet on 50% of the data ≈ unconstrained "
              "DeepONet on all of it (extrapolation 0.91% vs 0.90%).")
    c.gap(0.25)
    c.sub("4 · A floor in the data")
    c.figure("4_error_floor", width=INNER_W * .9, alt="Scatter of error against data asymmetry, and error split")
    c.caption("Error tracks how much each stored field breaks the symmetry (ρ = 0.96). The antisymmetric error "
              "equals the data's own asymmetry (1.24%); no model learns more than 6% of it.")
    c.gap(0.3)
    c.heading("CONCLUSIONS", space_after=0.1)
    c.paragraphs(["Under one protocol, U-Nets, DeepONets and residual generative models end within 0.4 points on "
                  "test (2.5–2.9%).",
                  "Generative models pay off only on extrapolation, where flow on a regression base is best.",
                  "Built-in symmetry is worth ~2 × the data for DeepONet; ~1.2% of the test error is in the data itself."], bullets=True)
    c.gap(0.3)
    c.paragraphs(["**References:** Ho et al., DDPM (2020); Lipman et al., Flow Matching (2023); Lu et al., DeepONet "
                  "(2021); Ronneberger et al., U-Net (2015).", "**Code:** " + REPO], space=0.04,
                 size=15, color=INK2)
    free.append(c.report())

    prs.save(out)
    return free


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
