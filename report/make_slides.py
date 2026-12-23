"""Presentation slides for the project, made with python-pptx from the paper's numbers and the logs.

    python report/make_slides.py      (needs: pip install python-pptx)

Writes report/OS-Fed_slides.pptx.
"""
import csv
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "OS-Fed_slides.pptx"

NAVY, INK, MUTED, LIGHT, LINE = "0F2A44", "1F2937", "4B5563", "EEF3F8", "C9D3E0"
FED, OS, GRAY, ECG, ECP, WHITE, ICE, GOOD = "0072B2", "D55E00", "8A8F98", "009E73", "CC79A7", "FFFFFF", "BFD3EA", "1B7F4B"
FONT, MONO = "Arial", "Courier New"
W, H = 13.333, 7.5


def rgb(h):
    return RGBColor.from_string(h)


def In(v):
    return Inches(v)


prs = Presentation()
prs.slide_width, prs.slide_height = In(W), In(H)
BLANK, TITLE_ONLY = prs.slide_layouts[6], prs.slide_layouts[5]
NUM = [0]


def set_bullet(p, level_indent=0.28):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(In(level_indent))))
    pPr.set("indent", str(-int(In(0.22))))
    for tag in ("a:buNone", "a:buChar", "a:buFont"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    bf = pPr.makeelement(qn("a:buFont"), {"typeface": FONT})
    bc = pPr.makeelement(qn("a:buChar"), {"char": "•"})
    pPr.append(bf)
    pPr.append(bc)


def fill_tf(tf, paras, size=16, color=INK, align=PP_ALIGN.LEFT, space=6, font=FONT):
    """paras: list of str or dict(text|runs, size, bold, color, bullet, align, italic, space)."""
    for i, p in enumerate(paras):
        if isinstance(p, str):
            p = {"text": p}
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = p.get("align", align)
        para.space_after = Pt(p.get("space", space))
        runs = p.get("runs") or [(p.get("text", ""), {})]
        for text, o in runs:
            r = para.add_run()
            r.text = text
            f = r.font
            f.name = o.get("font", p.get("font", font))
            f.size = Pt(o.get("size", p.get("size", size)))
            f.bold = o.get("bold", p.get("bold", False))
            f.italic = o.get("italic", p.get("italic", False))
            f.color.rgb = rgb(o.get("color", p.get("color", color)))
        if p.get("bullet"):
            set_bullet(para)


def text(s, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, margin=0.0, name=None, **kw):
    box = s.shapes.add_textbox(In(x), In(y), In(w), In(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, In(margin))
    fill_tf(tf, paras, **kw)
    return box


def shape(s, kind, x, y, w, h, fill=LIGHT, line=None, name=None, radius=None):
    sh = s.shapes.add_shape(kind, In(x), In(y), In(w), In(h))
    if name:
        sh.name = name
    sh.shadow.inherit = False
    if fill:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
    else:
        sh.fill.background()
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(1.25)
    else:
        sh.line.fill.background()
    if radius is not None and kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    return sh


def card(s, x, y, w, h, paras, fill=LIGHT, line=None, pad=0.18, anchor=MSO_ANCHOR.TOP, name=None, **kw):
    sh = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill=fill, line=line, name=name, radius=0.06)
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = In(pad)
    tf.margin_top = tf.margin_bottom = In(pad * 0.8)
    fill_tf(tf, paras, **kw)
    return sh


def badge(s, x, y, label, fill=OS, d=0.5, size=16, color=WHITE):
    sh = shape(s, MSO_SHAPE.OVAL, x, y, d, d, fill=fill, name=f"Badge {label}")
    tf = sh.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    fill_tf(tf, [{"text": label, "bold": True, "align": PP_ALIGN.CENTER, "space": 0}], size=size, color=color)
    return sh


def stat(s, x, y, w, big, label, color=OS, big_size=40, label_size=14, fill=LIGHT, h=1.55):
    card(s, x, y, w, h, [{"text": big, "size": big_size, "bold": True, "color": color, "space": 2},
                         {"text": label, "size": label_size, "color": INK, "space": 0}],
         fill=fill, anchor=MSO_ANCHOR.MIDDLE)


def footer(s, dark=False):
    NUM[0] += 1
    text(s, 0.6, 7.02, 8, 0.3, [{"text": "OS-Fed vs FedAvg  |  PDC Project, Air University", "size": 10,
                                 "color": ICE if dark else MUTED}], name="Footer")
    text(s, 11.9, 7.02, 0.85, 0.3, [{"text": str(NUM[0]), "size": 10, "align": PP_ALIGN.RIGHT,
                                     "color": ICE if dark else MUTED}], name="Slide number")


SECTIONS = [("The problem", "BACKGROUND"), ("OS-Fed:", "BACKGROUND"), ("Research questions", "METHODOLOGY"),
            ("Our system", "METHODOLOGY"), ("Emulating", "METHODOLOGY"), ("Experimental setup", "METHODOLOGY"),
            ("Our improvement", "METHODOLOGY: OUR IMPROVEMENT"), ("Results at a glance", "RESULTS"),
            ("Result:", "RESULTS: ACCURACY AND TRAFFIC"), ("Accuracy per round", "RESULTS: ACCURACY AND TRAFFIC"),
            ("Three training seeds", "RESULTS: ACCURACY AND TRAFFIC"), ("Error compensation", "RESULTS: ACCURACY AND TRAFFIC"),
            ("Round time", "RESULTS: TIME"), ("A faster round", "RESULTS: TIME"), ("New scenario", "RESULTS: TIME"),
            ("Slow clients", "RESULTS: TIME"), ("Is the time model", "RESULTS: VALIDATION"),
            ("Original paper", "DISCUSSION"), ("What we added", "DISCUSSION"), ("Limitations", "DISCUSSION")]


def content_slide(title, takeaway=None, notes=""):
    s = prs.slides.add_slide(TITLE_ONLY)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = In(0.6), In(0.35), In(12.1), In(0.75)
    tf = t.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.text = ""
    fill_tf(tf, [{"text": title, "bold": True, "size": 30, "color": NAVY, "space": 0}])
    sec = next((v for k, v in SECTIONS if title.startswith(k)), None)
    if sec:
        text(s, 9.2, 0.1, 3.5, 0.25, [{"text": sec, "size": 11, "bold": True, "color": OS, "align": PP_ALIGN.RIGHT}],
             name="Section")
    if takeaway:
        text(s, 0.6, 1.08, 12.1, 0.5, [{"text": takeaway, "size": 17, "color": MUTED, "italic": True}], name="Takeaway")
    footer(s)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def dark_slide(notes=""):
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(NAVY)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def table(s, x, y, w, rows, col_w, size=13, row_h=0.36, head=NAVY, bold_cells=(), align_right_from=1,
          highlight_rows=(), name=None):
    shp = s.shapes.add_table(len(rows), len(rows[0]), In(x), In(y), In(w), In(row_h * len(rows)))
    if name:
        shp.name = name
    tb = shp.table
    tb.first_row = True
    tb.horz_banding = False
    for j, cw in enumerate(col_w):
        tb.columns[j].width = In(cw)
    for i, row in enumerate(rows):
        tb.rows[i].height = In(row_h)
        for j, val in enumerate(row):
            c = tb.cell(i, j)
            c.margin_left = c.margin_right = In(0.08)
            c.margin_top = c.margin_bottom = In(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = rgb(head)
            elif i in highlight_rows:
                c.fill.fore_color.rgb = rgb("FBE3D3")
            else:
                c.fill.fore_color.rgb = rgb(WHITE if i % 2 else "F4F7FB")
            tf = c.text_frame
            tf.word_wrap = True
            tf.text = ""
            fill_tf(tf, [{"text": str(val), "size": size, "space": 0,
                          "bold": i == 0 or (i, j) in bold_cells,
                          "color": WHITE if i == 0 else INK,
                          "align": PP_ALIGN.RIGHT if (j >= align_right_from and i > 0) else PP_ALIGN.LEFT}])
    return tb


def style_chart(ch, legend=True, size=12):
    ch.font.name = FONT
    ch.font.size = Pt(size)
    ch.font.color.rgb = rgb(INK)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("DDE3EA")
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size)
    ca = ch.category_axis
    ca.has_major_gridlines = False
    ca.format.line.color.rgb = rgb("9AA5B1")
    ca.tick_labels.font.size = Pt(size)


def axis_title(axis, t, size=12):
    axis.has_title = True
    axis.axis_title.text_frame.text = t
    r = axis.axis_title.text_frame.paragraphs[0].runs[0]
    r.font.size = Pt(size)
    r.font.bold = False
    r.font.name = FONT
    r.font.color.rgb = rgb(MUTED)


def line_chart(s, x, y, w, h, series, ymax=80, xmax=100, ytitle="Test accuracy (%)", xtitle="Communication round",
               name=None, title=None):
    cd = XyChartData()
    for label, xs, ys, color, width, dash in series:
        se = cd.add_series(label)
        for a, b in zip(xs, ys):
            se.add_data_point(a, b)
    gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, In(x), In(y), In(w), In(h), cd)
    if name:
        gf.name = name
    ch = gf.chart
    style_chart(ch)
    for ser, (label, xs, ys, color, width, dash) in zip(ch.series, series):
        ser.smooth = False
        ser.format.line.color.rgb = rgb(color)
        ser.format.line.width = Pt(width)
        if dash:
            from pptx.enum.dml import MSO_LINE
            ser.format.line.dash_style = MSO_LINE.DASH
    va, ca = ch.value_axis, ch.category_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0, ymax, 20
    ca.minimum_scale, ca.maximum_scale, ca.major_unit = 0, xmax, 20 if xmax >= 60 else 5
    axis_title(va, ytitle)
    axis_title(ca, xtitle)
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.name = Pt(14), True, FONT
        r.font.color.rgb = rgb(NAVY)
    return ch


def column_chart(s, x, y, w, h, cats, series, title=None, fmt='0.0', ytitle=None, legend=True, point_colors=None,
                 name=None, label_size=12, gap=80):
    cd = CategoryChartData()
    cd.categories = cats
    for label, vals, _ in series:
        cd.add_series(label, vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, In(x), In(y), In(w), In(h), cd)
    if name:
        gf.name = name
    ch = gf.chart
    style_chart(ch, legend=legend)
    plot = ch.plots[0]
    plot.gap_width = gap
    plot.overlap = -10
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(label_size)
    dl.font.bold = True
    for ser, (_, _, color) in zip(ch.series, series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(color)
    if point_colors:
        for i, c in enumerate(point_colors):
            pt = ch.series[0].points[i]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = rgb(c)
    if title:
        ch.has_title = True
        ch.chart_title.text_frame.text = title
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.name = Pt(14), True, FONT
        r.font.color.rgb = rgb(NAVY)
    else:
        ch.has_title = False
    if ytitle:
        axis_title(ch.value_axis, ytitle)
    return ch


def arrow(s, x, y, w, h, fill=GRAY, kind=MSO_SHAPE.RIGHT_ARROW, name=None):
    return shape(s, kind, x, y, w, h, fill=fill, name=name)


def acc(run):
    with open(ROOT / "logs" / run / "rounds.csv") as f:
        rows = list(csv.DictReader(f))
    return [int(r["round"]) for r in rows], [100 * float(r["test_acc"]) for r in rows]


CNN_FED = acc("20261219_A_fedavg_cnn_noniid_wavg_s1__net0")
CNN_TUNED = acc("20261219_A_osfed_cnn_noniid_g4ec0_init01it200_s1__net0")
CNN_INIT = acc("20261219_A_osfed_cnn_noniid_g4ec0_s1__net0")
CNN_TUNED_EC = acc("20261220_A_osfed_cnn_noniid_g4ec1_init01it200_s1__net0")
RES_FED = acc("20261213_B_fedavg_resnet18_noniid_wavg_s1__net0")
RES_TUNED = acc("20261219_B_osfed_resnet18_noniid_g4ec0_init01it200_s1__net0")
RES_INIT = acc("20261219_B_osfed_resnet18_noniid_g4ec0_s1__net0")


SECTIONS = [("Abstract", "OVERVIEW"), ("The problem", "BACKGROUND"), ("Literature review", "BACKGROUND"),
            ("OS-Fed:", "PAPER WE IMPLEMENTED"), ("Research questions", "METHODOLOGY"),
            ("How we implemented", "METHODOLOGY: IMPLEMENTATION"), ("Tools and methods", "METHODOLOGY: IMPLEMENTATION"),
            ("Experimental setup", "METHODOLOGY"), ("Our improvements", "METHODOLOGY: OUR IMPROVEMENTS"),
            ("Results at a glance", "RESULTS"), ("Accuracy per round", "RESULTS: ACCURACY AND TRAFFIC"),
            ("Three training seeds", "RESULTS: ACCURACY AND TRAFFIC"),
            ("Error compensation", "RESULTS: ACCURACY AND TRAFFIC"), ("Time:", "RESULTS: TIME"),
            ("New scenario", "RESULTS: TIME"), ("Slow clients", "RESULTS: TIME AND VALIDATION"),
            ("Original paper", "DISCUSSION")]

# ---------------------------------------------------------------- 1. Title
s = dark_slide(notes=(
    "Assalam o Alaikum. Our project compares two federated learning methods: FedAvg, the standard method, and OS-Fed, "
    "a new method published at CVPR 2026. In FedAvg every client uploads its whole model in every round. In OS-Fed a "
    "client uploads only one small learned image. As the right side shows, for ResNet-18 that is 44.7 megabytes "
    "against about 13 kilobytes per client and round."))
text(s, 0.7, 0.75, 7.6, 0.4, [{"text": "PARALLEL AND DISTRIBUTED COMPUTING  |  SEMESTER PROJECT", "size": 14,
                               "bold": True, "color": "F4A261"}])
text(s, 0.7, 1.35, 7.6, 1.9, [{"text": "One Snapshot or a Full Model?", "size": 40, "bold": True, "color": WHITE}])
text(s, 0.7, 2.95, 7.4, 1.3, [{"text": "A reduced reproduction of OS-Fed (CVPR 2026) with emulated networks and "
                                       "slow clients, compared with FedAvg", "size": 21, "color": ICE}])
for i, (n, r) in enumerate([("Afia Aziz", "Roll No. 231561"), ("Muhammad Bilal", "Lecturer")]):
    text(s, 0.7 + i * 3.0, 4.55, 2.9, 0.8, [{"text": n, "size": 15, "bold": True, "color": WHITE, "space": 2},
                                            {"text": r, "size": 12, "color": ICE}])
text(s, 0.7, 5.5, 7.6, 0.4, [{"text": "Air University, Islamabad  |  December 2026", "size": 14, "color": ICE}])
card(s, 8.85, 1.2, 3.85, 2.25, [{"text": "FedAvg upload", "size": 15, "color": ICE, "space": 4},
                                {"text": "44.7 MB", "size": 44, "bold": True, "color": "6CB4E4", "space": 2},
                                {"text": "per client and round (ResNet-18)", "size": 13, "color": ICE}],
     fill="16385A", anchor=MSO_ANCHOR.MIDDLE)
card(s, 8.85, 3.75, 3.85, 2.25, [{"text": "OS-Fed upload", "size": 15, "color": ICE, "space": 4},
                                 {"text": "12.9 KB", "size": 44, "bold": True, "color": "F4A261", "space": 2},
                                 {"text": "one image + 16 labels, any model", "size": 13, "color": ICE}],
     fill="16385A", anchor=MSO_ANCHOR.MIDDLE)
footer(s, dark=True)

# ---------------------------------------------------------------- 2. Abstract
s = content_slide("Abstract", "The whole project on one slide", notes=(
    "Here is the abstract of our work. The problem: in FedAvg every client uploads its full model in every round, which "
    "is slow on limited links. OS-Fed replaces this upload with one small learned image, called a snapshot. We "
    "implemented FedAvg and a reduced OS-Fed for CIFAR-10 with ten clients as separate processes, and emulated limited "
    "bandwidth, delay and slow clients. The snapshot cuts the upload by 169 to 3,457 times, but accuracy also falls. Our "
    "improvement, a weaker starting noise and more optimizer steps, raised the CNN accuracy from 43.3 to 52.1 percent "
    "over three seeds at the same upload. FedAvg stays faster with equal bandwidth in both directions; OS-Fed wins when "
    "only the upload is slow."))
abs_cards = [("Problem", NAVY, "FedAvg uploads a full model from every client in every round, which is slow on "
                               "limited links. OS-Fed (CVPR 2026) uploads one small learned image instead."),
             ("What we did", NAVY, "Implemented FedAvg and a reduced OS-Fed for CIFAR-10 with 10 clients as separate "
                                   "processes; emulated limited bandwidth, delay, slow uploads and slow clients."),
             ("Our improvement", OS, "Safeguards and a tuned start for the snapshot: CNN accuracy 43.3% → 52.1% "
                                     "(3 seeds) at the same upload; ResNet-18 learns (10% → 27.5%)."),
             ("Key results", OS, "Upload 169× to 3,457× smaller, but accuracy below FedAvg (52.1% vs 66.8%). FedAvg is "
                                 "faster with equal bandwidth; OS-Fed wins when only the upload is slow.")]
for i, (head, col, body) in enumerate(abs_cards):
    cx, cy = 0.6 + (i % 2) * 6.15, 1.75 + (i // 2) * 2.6
    c = card(s, cx, cy, 5.95, 2.4, [{"text": head, "size": 19, "bold": True, "color": col, "space": 8},
                                    {"text": body, "size": 16}], pad=0.25)
    c.text_frame.margin_left = In(1.0)
    badge(s, cx + 0.25, cy + 0.25, str(i + 1), fill=col, d=0.55, size=16)

# ---------------------------------------------------------------- 3. Problem
s = content_slide("The problem: every round uploads a full model",
                  "In federated learning the data stay on the clients, but the models travel in every round",
                  notes=(
    "Federated learning trains one model on data that stay on many devices. In each round the server sends the "
    "model, every client trains it on local data, and sends the model back. The server averages them; this is FedAvg. "
    "ResNet-18 has 11.2 million parameters, so 44.7 MB in 32-bit numbers. With 10 clients that is 447 MB of upload per "
    "round, and 44.7 GB over 100 rounds. Home and mobile links usually upload more slowly than they download, so the "
    "upload is the bottleneck."))
steps = [("1", "Server sends the global model to all clients"), ("2", "Each client trains on its own data"),
         ("3", "Each client uploads its full model"), ("4", "Server averages the models (weighted by data size)")]
for i, (n, t) in enumerate(steps):
    y = 1.85 + i * 1.12
    badge(s, 0.6, y, n, fill=NAVY if i != 2 else OS, d=0.6, size=18)
    text(s, 1.4, y + 0.02, 5.2, 0.6, [{"text": t, "size": 17, "color": INK, "bold": i == 2}],
         anchor=MSO_ANCHOR.MIDDLE)
stat(s, 7.2, 1.75, 5.5, "44.7 MB", "upload per client and round (ResNet-18, 11.2 M parameters)", color=FED)
stat(s, 7.2, 3.45, 5.5, "447 MB", "upload per round with 10 clients", color=FED)
stat(s, 7.2, 5.15, 5.5, "44.7 GB", "upload for 100 rounds, before any download", color=OS)

# ---------------------------------------------------------------- 4. Literature review
s = content_slide("Literature review: previous work",
                  "OS-Fed combines two lines of work: compressing updates and matching gradients",
                  notes=(
    "This is the previous work our project builds on. FedAvg by McMahan and others is the standard method and our "
    "baseline. Zhao and Hsu showed that data that differ between clients lower accuracy, and Hsu introduced the "
    "Dirichlet split we use. To reduce the upload, Deep Gradient Compression sends only large values and QSGD sends "
    "quantized values; error feedback by Karimireddy keeps the part that was not sent and adds it later, which is the "
    "idea behind OS-Fed's error compensation. Dataset condensation and Deep Leakage from Gradients learn synthetic "
    "images whose gradients match real ones. OS-Fed, the paper we implemented, uses this gradient matching to compress "
    "a whole update into one image. The gap: the paper reports accuracy and upload size, but not training time under "
    "limited networks, and some optimizer settings and the code are not public."))
rows = [["Area", "Previous work", "Main idea", "Use in our project"],
        ["Federated learning", "McMahan et al., AISTATS 2017 (FedAvg)", "local epochs, weighted averaging",
         "our baseline"],
        ["Non-IID data", "Zhao et al. 2018; Hsu et al. 2019", "different client data lowers accuracy",
         "Dirichlet split, α = 0.5"],
        ["Update compression", "Lin et al., ICLR 2018 (DGC); Alistarh et al., NeurIPS 2017 (QSGD)",
         "send only large or quantized values", "other ways to shrink the upload"],
        ["Error feedback", "Karimireddy et al., ICML 2019", "add the unsent part to the next message",
         "OS-Fed's error compensation"],
        ["Gradient matching", "Zhao et al., ICLR 2021; Zhu et al., NeurIPS 2019",
         "synthetic images whose gradients match real ones", "how the snapshot is learned"],
        ["One snapshot", "Qian et al., CVPR 2026 (OS-Fed)", "one image + labels replaces the update",
         "the paper we implemented"]]
table(s, 0.6, 1.7, 12.1, rows, [2.2, 4.0, 3.3, 2.6], size=13, row_h=0.56, align_right_from=9, highlight_rows=(6,))
card(s, 0.6, 5.9, 12.1, 0.9, [{"runs": [("Gap we address: ", {"bold": True, "color": OS}),
                                        ("the OS-Fed paper reports accuracy and upload size, but not training time "
                                         "under limited bandwidth, delay or slow clients; optimizer settings and code "
                                         "are not public.", {})], "size": 15, "space": 0}], anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 5. OS-Fed
s = content_slide("OS-Fed: upload one learned image instead of the model",
                  "Qian et al., \"OS-Fed: One Snapshot Is All You Need\", CVPR 2026",
                  notes=(
    "OS-Fed keeps local training but changes what is uploaded. After training, the client computes its update. Then "
    "it learns a snapshot: one 32 by 32 colour image and 16 label vectors. The image is cut into a 4 by 4 grid and "
    "each cell is enlarged, which gives 16 synthetic samples. The client optimizes the image and labels with L-BFGS so "
    "that their gradient matches its update. Only 12,928 bytes are uploaded. The server computes the gradient of all "
    "snapshots and takes one step. With error compensation the missed part is added to the next update. We call one "
    "minus the matching loss the captured share."))
flow = [("Train locally", "K epochs of SGD on the client's own data"),
        ("Compute update", "Δw = old weights − new weights (+ stored error with EC)"),
        ("Learn snapshot", "1 image 3×32×32 + 16 labels; L-BFGS makes its gradient match Δw"),
        ("Upload 12.9 KB", "12,928 bytes, the same size for the CNN and for ResNet-18"),
        ("Server step", "gradient of all 10 snapshots, one step of size 1.0")]
for i, (a, b) in enumerate(flow):
    x = 0.6 + i * 2.5
    card(s, x, 1.8, 2.15, 2.35, [{"text": a, "size": 17, "bold": True, "color": OS if i in (2, 3) else NAVY,
                                  "space": 6}, {"text": b, "size": 14, "color": INK}],
         fill=LIGHT if i not in (2, 3) else "FBE3D3")
    if i < 4:
        arrow(s, x + 2.18, 2.8, 0.3, 0.35, fill=GRAY)
card(s, 0.6, 4.45, 3.9, 2.35, [{"text": "Snapshot layout", "size": 16, "bold": True, "color": NAVY, "space": 6},
                               {"text": "4×4 grid of 8×8 cells, each cell enlarged to 32×32 with bilinear "
                                        "interpolation: 16 synthetic training samples from one image", "size": 14}])
card(s, 4.7, 4.45, 3.9, 2.35, [{"text": "Matching loss", "size": 16, "bold": True, "color": NAVY, "space": 6},
                               {"text": "‖∇L(snapshot) − Δg‖² / ‖Δg‖²", "size": 15, "bold": True, "color": OS,
                                "space": 6},
                               {"text": "0 = perfect, 1 = no better than sending nothing. Captured share = 1 − loss.",
                                "size": 14}])
card(s, 8.8, 4.45, 3.9, 2.35, [{"text": "Error compensation (EC)", "size": 16, "bold": True, "color": NAVY,
                                "space": 6},
                               {"text": "The part of the update the snapshot missed is stored and added to the next "
                                        "round's update. The paper reports a gain from it.", "size": 14}])

# ---------------------------------------------------------------- 6. Questions and methodology
s = content_slide("Research questions and methodology",
                  "The paper reports accuracy and upload size, but not time under limited networks",
                  notes=(
    "We asked three questions: how accuracy and traffic compare, how bandwidth, delay and slow clients change the "
    "time, and how much the result depends on snapshot settings the paper does not report. On the right is our "
    "methodology in six steps: implement both methods from the paper, split the data once, train on a GPU and log "
    "everything, tune only by matching loss and repeat with three seeds, calculate the time for each network condition, "
    "and validate that calculation with real emulated runs."))
qs = ["How do accuracy and traffic of OS-Fed compare with FedAvg in a small, controlled setup?",
      "How do bandwidth, delay and slow clients change the time of both methods?",
      "How much does the result depend on snapshot settings that the paper does not report?"]
text(s, 0.6, 1.75, 5.4, 0.4, [{"text": "Research questions", "size": 20, "bold": True, "color": NAVY}])
for i, q in enumerate(qs):
    y = 2.35 + i * 1.45
    badge(s, 0.6, y, f"Q{i + 1}", fill=NAVY, d=0.62, size=15)
    text(s, 1.4, y - 0.05, 4.6, 1.3, [{"text": q, "size": 16}])
text(s, 6.6, 1.75, 6.1, 0.4, [{"text": "Methodology", "size": 20, "bold": True, "color": NAVY}])
ms = [("Implement", "FedAvg and OS-Fed in PyTorch from the paper, one process per client"),
      ("Split data", "CIFAR-10 over 10 clients, Dirichlet 0.5, the same split for every run"),
      ("Train and log", "GPU runs; accuracy, bytes and compute time per client and round"),
      ("Tune fairly", "snapshot settings by matching loss only; CNN with seeds 1, 2, 3"),
      ("Calculate time", "round time for every network condition from the logged compute times"),
      ("Validate", "compare with real emulated runs of 10 client processes")]
for i, (a, b) in enumerate(ms):
    y = 2.3 + i * 0.76
    badge(s, 6.6, y + 0.09, str(i + 1), fill=OS, d=0.48, size=14)
    card(s, 7.25, y, 5.45, 0.66, [{"runs": [(a + ": ", {"bold": True, "color": OS}), (b, {})], "size": 14,
                                   "space": 0}], anchor=MSO_ANCHOR.MIDDLE, pad=0.12)

# ---------------------------------------------------------------- 7. Implementation
s = content_slide("How we implemented it: a real multi-process system",
                  "One server and ten client processes exchange messages; networks are emulated per client",
                  notes=(
    "This is how we implemented and deployed it. One server process and ten client processes run in parallel and "
    "exchange messages in synchronous rounds. The server sends the model, waits for all clients, aggregates and "
    "evaluates, and detects clients that stop working. Every tensor in every message is counted in bytes, in both "
    "directions. Each client has its own emulated link: a message of B bytes at b Mbps with delay d takes 8B over 10 to "
    "the 6 b plus d, and the client really pauses for that time. Slow clients also pause for extra compute time. "
    "Because the server waits for the slowest client, the round time is the maximum over clients. For the long GPU runs "
    "we used a single-process runner with the same code; both runners gave the same bytes and accuracy within 0.3 "
    "points."))
card(s, 0.6, 3.0, 1.9, 1.5, [{"text": "Server", "size": 18, "bold": True, "color": WHITE, "space": 2,
                              "align": PP_ALIGN.CENTER},
                             {"text": "aggregate, evaluate", "size": 12, "color": ICE, "align": PP_ALIGN.CENTER}],
     fill=NAVY, anchor=MSO_ANCHOR.MIDDLE, pad=0.1)
arrow(s, 2.6, 2.6, 1.3, 0.4, fill=FED)
text(s, 2.55, 1.75, 1.5, 0.8, [{"text": "Download: full model", "size": 12, "color": FED, "bold": True}])
arrow(s, 2.6, 4.9, 1.3, 0.4, fill=OS, kind=MSO_SHAPE.LEFT_ARROW)
text(s, 2.55, 5.4, 1.5, 1.2, [{"text": "Upload: model or snapshot", "size": 12, "color": OS, "bold": True}])
for i in range(10):
    col, row = divmod(i, 5)
    card(s, 4.05 + col * 1.1, 1.75 + row * 1.0, 0.98, 0.82, [{"text": f"Client {i + 1}", "size": 11, "bold": True,
                                                               "color": NAVY, "align": PP_ALIGN.CENTER, "space": 0}],
         fill=LIGHT, line=LINE, anchor=MSO_ANCHOR.MIDDLE, pad=0.03)
pts = ["One OS process per client (torch.multiprocessing, spawn), synchronous rounds",
       "Server waits for the slowest client and detects failed clients",
       "Bytes of every tensor counted, upload and download separately",
       "Single-process GPU runner for long runs: same bytes, accuracy within 0.3 points"]
text(s, 6.5, 1.75, 6.2, 2.6, [{"text": p, "bullet": True, "size": 15, "space": 8} for p in pts])
card(s, 6.5, 4.4, 6.2, 2.4, [{"text": "Network emulation and time model", "size": 15, "bold": True, "color": NAVY,
                              "space": 6},
                             {"text": "T(B) = 8B / (10⁶ · b) + d", "size": 20, "bold": True, "color": OS,
                              "font": "Cambria Math", "space": 4},
                             {"text": "Rₜ = maxᵢ ( T_down + sᵢ·cᵢ + T_up )", "size": 20, "bold": True, "color": OS,
                              "font": "Cambria Math", "space": 6},
                             {"text": "b bandwidth, d delay, sᵢ slowdown, cᵢ compute time. Conditions such as bw10, "
                                      "d50, slow2x2, bw100-up1.", "size": 13}])

# ---------------------------------------------------------------- 8. Tools and methods
s = content_slide("Tools and methods we used",
                  "Everything is open, scripted and reproducible from configuration files",
                  notes=(
    "These are the tools and methods. We wrote everything in Python with PyTorch; client processes use "
    "torch.multiprocessing. Experiments are described in YAML configuration files, and every run writes CSV logs. We "
    "analysed the logs with pandas and plotted with matplotlib. Long runs used a Tesla T4 GPU on Kaggle; process and "
    "network tests used an Ubuntu virtual machine. Code is versioned with Git on GitHub, and the paper is written in "
    "LaTeX in the IEEE format. On the method side: FedAvg, the OS-Fed snapshot with gradient matching and L-BFGS with a "
    "strong-Wolfe line search, error compensation, a Dirichlet non-IID split, network emulation with pauses, our time "
    "model, three training seeds, and automatic tests."))
tools = [("Python 3 + PyTorch", "models, training, snapshot optimization"),
         ("torch.multiprocessing", "one process per client, message queues"),
         ("YAML configs + CSV logs", "one file per experiment, every round logged"),
         ("pandas + matplotlib", "tables and graphs from the logs"),
         ("Kaggle Tesla T4 GPU", "100-round accuracy runs"),
         ("Ubuntu VM, 4 CPU cores", "process, network and emulation tests"),
         ("Git + GitHub", "version control, public code and logs"),
         ("LaTeX (IEEEtran)", "the paper in IEEE format")]
methods = [("FedAvg", "weighted averaging of client models (baseline)"),
           ("Gradient matching + L-BFGS", "learn the snapshot; strong-Wolfe line search"),
           ("Error compensation", "carry the missed part of an update to the next round"),
           ("Dirichlet split (α = 0.5)", "non-IID data over 10 clients"),
           ("Network emulation", "pauses for bandwidth, delay and slow clients"),
           ("Time model", "round time = slowest client; validated on 7 runs"),
           ("Three training seeds", "mean ± standard deviation"),
           ("Automatic tests", "FedAvg, OS-Fed, network, time model")]
for col, (head, items, color) in enumerate((("Tools", tools, NAVY), ("Methods", methods, OS))):
    x = 0.6 + col * 6.15
    text(s, x, 1.65, 5.95, 0.4, [{"text": head, "size": 20, "bold": True, "color": color}])
    for i, (a, b) in enumerate(items):
        y = 2.15 + i * 0.6
        card(s, x, y, 5.95, 0.52, [{"runs": [(a + ":  ", {"bold": True, "color": color}), (b, {})], "size": 14,
                                    "space": 0}], anchor=MSO_ANCHOR.MIDDLE, pad=0.12)

# ---------------------------------------------------------------- 9. Setup
s = content_slide("Experimental setup",
                  "Same split, model, rounds and learning rate for both methods",
                  notes=(
    "This table compares our setup with the CIFAR-10 setup of the paper. Same 10 clients and the same Dirichlet split, "
    "which is non-IID: clients have between 1,996 and 11,063 images. The small CNN is our main model because it is cheap "
    "enough for three seeds; ResNet-18 like the paper but with 30 rounds of 2 epochs because of GPU time, with group "
    "normalization. Settings the paper does not report are marked."))
rows = [["", "OS-Fed paper", "This work"], ["Dataset", "CIFAR-10", "CIFAR-10"],
        ["Model", "ResNet-18", "Small CNN (545,098 params); ResNet-18"], ["Clients", "10", "10"],
        ["Data split", "Dirichlet α = 0.5", "Dirichlet α = 0.5 (1,996 to 11,063 images)"],
        ["Rounds × local epochs", "100 × 5", "CNN 100 × 5; ResNet-18 30 × 2"],
        ["Learning rate", "0.01, cosine", "0.01, cosine, plain SGD"], ["Snapshot grid", "4×4, 2×2", "4×4"],
        ["Error compensation", "Yes", "Off in main runs; tested on the CNN"], ["Batch size", "Not reported", "64"],
        ["Normalization", "Not reported", "None (CNN); group norm (ResNet-18)"],
        ["L-BFGS steps", "Not reported", "50 (initial); 200 (tuned)"]]
table(s, 0.6, 1.7, 8.1, rows, [2.4, 2.1, 3.6], size=13, row_h=0.42, align_right_from=9)
card(s, 9.0, 1.7, 3.7, 5.05, [{"text": "Runs", "size": 17, "bold": True, "color": NAVY, "space": 8},
                              {"text": "Same data split (seed 100) for every run", "bullet": True, "size": 14},
                              {"text": "Training seeds 1, 2, 3 for the small CNN", "bullet": True, "size": 14},
                              {"text": "FedAvg weights clients by data size, OS-Fed equally (as in the paper)",
                               "bullet": True, "size": 14},
                              {"text": "Settings chosen by training or matching loss, never by test accuracy",
                               "bullet": True, "size": 14}])

# ---------------------------------------------------------------- 10. Improvements
s = content_slide("Our improvements to the snapshot optimization",
                  "The paper names L-BFGS but not its steps, step size or starting point",
                  notes=(
    "Our improvements. First, safeguards. In our first ResNet-18 run 96 of 300 client updates were worse than sending "
    "nothing and accuracy stayed at 10 percent. We added a strong-Wolfe line search, kept the best snapshot instead of "
    "the last one, and replaced a snapshot whose loss is still 1 or more by a zero-gradient snapshot of the same size. "
    "ResNet-18 then reached 27.5 percent. Second, a tuned start: noise 0.1 instead of 1.0 and 200 instead of 50 "
    "L-BFGS steps. The chart shows it captures 45.5 percent of the update instead of 26.4. In training it raised the "
    "CNN accuracy by 8.8 points on average over three seeds, with exactly the same upload. The cost is more compute "
    "time per snapshot. We kept the server step of 1.0 from the paper, because it reduced the training loss the most."))
text(s, 0.6, 1.65, 6.0, 0.4, [{"text": "1. Safeguards", "size": 19, "bold": True, "color": NAVY}])
for i, (a, b) in enumerate([("Strong-Wolfe line search", "L-BFGS steps cannot overshoot"),
                            ("Keep the best snapshot", "send the best one seen, not the last one"),
                            ("Reject bad snapshots", "if loss ≥ 1, send a zero-gradient snapshot")]):
    card(s, 0.6, 2.15 + i * 0.78, 6.0, 0.68, [{"runs": [(a + ":  ", {"bold": True, "color": OS}), (b, {})],
                                               "size": 14, "space": 0}], anchor=MSO_ANCHOR.MIDDLE, pad=0.14)
card(s, 0.6, 4.6, 6.0, 1.0, [{"runs": [("10%", {"color": GRAY}), ("  →  ", {"color": MUTED}),
                                       ("27.5%", {"color": OS})], "size": 30, "bold": True, "space": 0},
                             {"text": "ResNet-18 OS-Fed accuracy before and after", "size": 13}],
     anchor=MSO_ANCHOR.MIDDLE, pad=0.14)
card(s, 0.6, 5.8, 6.0, 1.0, [{"text": "2. Tuned start: noise std 0.1 (was 1.0) and up to 200 L-BFGS steps (was 50). "
                                      "Upload unchanged: 12,928 bytes.", "size": 14, "bold": True, "color": NAVY}],
     anchor=MSO_ANCHOR.MIDDLE, pad=0.14)
ch = column_chart(s, 6.9, 1.65, 3.6, 5.15, ["1.0\n50", "1.0\n200", "0.1\n50", "0.1\n200"],
                  [("Captured share (%)", (26.4, 33.8, 40.0, 45.5), GRAY)], legend=False,
                  point_colors=[GRAY, GRAY, GRAY, OS], title="Captured share (%) by noise and steps",
                  name="Chart captured share", gap=60)
ch.value_axis.maximum_scale, ch.value_axis.minimum_scale = 60, 0
stat(s, 10.7, 1.65, 2.0, "+8.8", "points CNN accuracy (3 seeds)", color=OS, big_size=32, h=1.65)
stat(s, 10.7, 3.4, 2.0, "9 vs 86", "rounds to 40% (seed 1)", color=OS, big_size=26, h=1.65)
stat(s, 10.7, 5.15, 2.0, "1.4–2.4 s", "snapshot time (was 0.5 s)", color=GRAY, big_size=22, h=1.65)

# ---------------------------------------------------------------- 11. Results at a glance
s = content_slide("Results at a glance: answers to the three questions",
                  "Details and numbers follow on the next slides",
                  notes=(
    "Here are the answers to our three questions. One: the upload becomes 169 to 3,457 times smaller, but accuracy "
    "falls, 52.1 against 66.8 percent on the CNN, and total traffic to a given accuracy is higher. Two: an OS-Fed round "
    "is faster only on slow links; with equal bandwidth FedAvg reaches the targets first, but with a slow upload OS-Fed "
    "reaches 40 percent first. Three: the settings matter a lot; our tuned start adds 8.8 points, our safeguards let "
    "ResNet-18 learn, and error compensation was unstable."))
ans = [("Q1", "Accuracy and traffic", NAVY,
        ["Upload 169× (CNN) to 3,457× (ResNet-18) smaller",
         "Accuracy lower: 52.1% vs 66.8% (CNN, 3 seeds); 28.5% vs 66.8% (ResNet-18)",
         "More total traffic at equal accuracy (download + more rounds)"]),
       ("Q2", "Time under real conditions", NAVY,
        ["OS-Fed round faster only below about 11 Mbps (CNN) and 34 Mbps (ResNet-18)",
         "Equal bandwidth: FedAvg reaches the targets first",
         "Slow upload: OS-Fed reaches 40% first (34–40 s vs 59–66 s)"]),
       ("Q3", "Effect of snapshot settings", OS,
        ["Tuned start: +8.8 points on the CNN at the same upload",
         "Safeguards: ResNet-18 OS-Fed from 10% to 27.5%",
         "Error compensation unstable with both settings"])]
for i, (q, head, col, pts) in enumerate(ans):
    x = 0.6 + i * 4.1
    badge(s, x, 1.75, q, fill=col, d=0.62, size=15)
    text(s, x + 0.75, 1.8, 3.15, 0.55, [{"text": head, "size": 18, "bold": True, "color": NAVY}],
         anchor=MSO_ANCHOR.MIDDLE)
    card(s, x, 2.6, 3.9, 3.4, [{"text": p, "bullet": True, "size": 17, "space": 14} for p in pts], pad=0.22)

# ---------------------------------------------------------------- 12. Accuracy curves
s = content_slide("Accuracy per round",
                  "Upload 169× (CNN) and 3,457× (ResNet-18) smaller, but OS-Fed stays far below FedAvg",
                  notes=(
    "Here are the accuracy curves with seed 1. On the small CNN FedAvg reaches 66.3 percent. The initial OS-Fed in "
    "gray learns slowly and reaches 40 percent only after 86 rounds; our tuned start in orange reaches it after 9 rounds "
    "and ends at 50.8. On ResNet-18 both OS-Fed versions stay below 30 percent while FedAvg reaches 66.8. The upload "
    "sizes agree with the paper, 447.2 and 0.12 MB, but the paper reports a gap of only 2.7 points, which we could not "
    "reproduce."))
line_chart(s, 0.6, 1.65, 6.15, 5.2, [("FedAvg", *CNN_FED, FED, 2.25, False),
                                      ("OS-Fed, tuned (ours)", *CNN_TUNED, OS, 2.25, False),
                                      ("OS-Fed, initial", *CNN_INIT, GRAY, 2.0, False)], name="Chart CNN accuracy",
           title="Small CNN, 100 rounds (final: 66.3 / 50.8 / 43.7%)")
line_chart(s, 6.95, 1.65, 5.75, 5.2, [("FedAvg", *RES_FED, FED, 2.25, False),
                                       ("OS-Fed, tuned (ours)", *RES_TUNED, OS, 2.25, False),
                                       ("OS-Fed, initial", *RES_INIT, GRAY, 2.0, False)], xmax=30,
           name="Chart ResNet accuracy", title="ResNet-18, 30 rounds (final: 66.8 / 28.5 / 27.5%)")

# ---------------------------------------------------------------- 13. Three seeds
s = content_slide("Three training seeds confirm the improvement",
                  "Small CNN, same data split, seeds 1, 2 and 3 (mean ± sample standard deviation)",
                  notes=(
    "To check that the improvement is not luck, we repeated the CNN runs with three training seeds. FedAvg reaches "
    "66.8 plus minus 0.5 percent, the initial OS-Fed 43.3 plus minus 0.5, our tuned version 52.1 plus minus 1.2, better "
    "with every seed, but still 14.7 points behind FedAvg. Error compensation added to the tuned version gives 41.0 plus "
    "minus 5.7."))
ch = column_chart(s, 0.6, 1.65, 5.9, 4.75, ["FedAvg", "OS-Fed\ninitial", "OS-Fed\ntuned (ours)", "OS-Fed\ntuned + EC"],
                  [("Mean final accuracy (%)", (66.81, 43.27, 52.10, 40.99), FED)], legend=False,
                  point_colors=[FED, GRAY, OS, ECP], title="Mean final accuracy over 3 seeds (%)",
                  name="Chart seeds")
ch.value_axis.maximum_scale, ch.value_axis.minimum_scale = 80, 0
text(s, 0.6, 6.5, 5.9, 0.35, [{"text": "± std: FedAvg 0.5, initial 0.5, tuned 1.2, tuned + EC 5.7", "size": 12,
                               "color": MUTED, "align": PP_ALIGN.CENTER}])
rows = [["Method", "Seed", "Final acc. (%)", "Rounds to 40%", "Rounds to 48.3%"],
        ["FedAvg", "1 / 2 / 3", "66.3 / 67.3 / 66.9", "3 / 3 / 3", "4 / 4 / 4"],
        ["OS-Fed, initial", "1 / 2 / 3", "43.7 / 43.4 / 42.8", "86 / 88 / 91", "– / – / –"],
        ["OS-Fed, tuned", "1 / 2 / 3", "50.8 / 53.3 / 52.2", "9 / 8 / 9", "88 / 30 / 54"],
        ["Tuned + EC", "1 / 2 / 3", "45.3 / 43.2 / 34.5", "14 / 12 / 11", "28 / 34 / 24"]]
table(s, 6.8, 1.75, 5.9, rows, [1.35, 0.75, 1.8, 1.0, 1.0], size=12, row_h=0.62, align_right_from=1,
      highlight_rows=(3,))
stat(s, 6.8, 5.1, 2.85, "+7.2 to +9.9", "points over initial, every seed", color=OS, big_size=28, h=1.7)
stat(s, 9.85, 5.1, 2.85, "14.7", "points still behind FedAvg (mean)", color=GRAY, big_size=28, h=1.7)

# ---------------------------------------------------------------- 14. Error compensation
s = content_slide("Error compensation: an honest negative result",
                  "The paper reports a gain from EC; in our setup it made training unstable with both settings",
                  notes=(
    "The paper reports a gain from error compensation. In our setup it was unstable. With the initial settings it ended "
    "at 31.4 against 43.7 percent. With our tuned settings it ended at 41.0 against 52.1 over three seeds, worse with "
    "every seed. EC helps for a while and peaks near round 40, then accuracy jumps by about 8 points per round. The "
    "captured share falls below 1 percent: the stored error grows faster than a snapshot can send it. So EC stays off "
    "in our main runs."))
line_chart(s, 0.6, 1.65, 7.3, 5.2, [("OS-Fed, tuned (ours)", *CNN_TUNED, OS, 2.25, False),
                                     ("OS-Fed, tuned + EC", *CNN_TUNED_EC, ECP, 1.75, False)],
           name="Chart EC accuracy", title="Small CNN, seed 1")
stat(s, 8.2, 1.65, 2.15, "52.1%", "tuned, no EC (3 seeds)", color=OS, big_size=30, h=1.45)
stat(s, 10.55, 1.65, 2.15, "41.0%", "tuned + EC (3 seeds, ± 5.7)", color=ECP, big_size=30, h=1.45)
card(s, 8.2, 3.3, 4.5, 3.5, [
    {"text": "Initial + EC: 31.4% vs 43.7% without EC", "bullet": True, "size": 14},
    {"text": "Tuned + EC: worse with every seed (45.3 / 43.2 / 34.5)", "bullet": True, "size": 14},
    {"text": "Peaks of 51.1 to 53.9% near round 40, then not held", "bullet": True, "size": 14},
    {"text": "Last 50 rounds: about 8 points change per round (0.4 without EC)", "bullet": True, "size": 14},
    {"text": "Captured share < 1%: the stored error grows faster than a snapshot can send it", "bullet": True,
     "size": 14}])

# ---------------------------------------------------------------- 15. Time
s = content_slide("Time: a faster round is not faster training",
                  "An OS-Fed round wins only below about 11 Mbps (CNN), but OS-Fed needs many more rounds",
                  notes=(
    "Now time, with the same bandwidth in both directions. Without a limit FedAvg has the shorter round, because OS-Fed "
    "computes the snapshot. As bandwidth falls FedAvg's upload becomes expensive; the break-even bandwidth is about 11 "
    "Mbps for the CNN and 34 for ResNet-18. But a faster round is not faster training: to reach 48.3 percent FedAvg needs "
    "4 rounds and OS-Fed 88, so FedAvg arrives first in every condition, even at 1 Mbps: 148 against 1,883 seconds. "
    "Counting the download too, FedAvg needs 174 MB and OS-Fed 1,930 MB to reach 48.3 percent."))
column_chart(s, 0.6, 1.65, 6.6, 5.15, ["No limit", "100 Mbps", "10 Mbps", "1 Mbps"],
             [("FedAvg", (2.2, 2.6, 5.7, 37.1), FED), ("OS-Fed, tuned", (3.8, 4.0, 5.6, 21.4), OS)],
             title="Small CNN: mean round time (s), same bandwidth both ways", name="Chart CNN round time", gap=60)
stat(s, 7.5, 1.65, 2.5, "4 vs 88", "rounds to 48.3%, FedAvg vs OS-Fed", color=NAVY, big_size=30, h=1.6)
stat(s, 10.2, 1.65, 2.5, "148 vs 1,883 s", "time to 48.3% at 1 Mbps", color=NAVY, big_size=22, h=1.6)
card(s, 7.5, 3.45, 5.2, 3.35, [
    {"text": "Break-even bandwidth: about 11 Mbps (CNN) and 34 Mbps (ResNet-18)", "bullet": True, "size": 14},
    {"text": "At 1 Mbps an OS-Fed round takes 58% (CNN) and 53% (ResNet-18) of a FedAvg round", "bullet": True,
     "size": 14},
    {"text": "Total traffic to 48.3%: FedAvg 174 MB, OS-Fed 1,930 MB (only 11 MB upload)", "bullet": True,
     "size": 14},
    {"text": "Counting only the upload, as the paper does, hides this", "bullet": True, "size": 14, "bold": True}])

# ---------------------------------------------------------------- 16. Slow uploads
s = content_slide("New scenario: slow uploads, where OS-Fed wins",
                  "Download fixed at 100 Mbps, only the upload limited (not studied in the paper)",
                  notes=(
    "This scenario is our own addition. Many real links upload much more slowly than they download. We keep the "
    "download at 100 Mbps and lower only the upload. FedAvg slows down in proportion to its upload, while OS-Fed hardly "
    "changes. At 1 Mbps upload OS-Fed reaches 40 percent on the CNN in 40 seconds and FedAvg in 59; seeds 2 and 3 "
    "confirm it. For 48.3 percent, close to OS-Fed's best, FedAvg stays faster down to 0.5 Mbps. We also ran this "
    "condition with real emulated processes; the formula was within 0.4 percent."))
rows = [["Upload", "CNN 40%\nFedAvg", "CNN 40%\nOS-Fed", "CNN 48.3%\nFedAvg", "CNN 48.3%\nOS-Fed",
         "ResNet 27.1%\nFedAvg", "ResNet 27.1%\nOS-Fed"],
        ["10 Mbps", "12", "39", "16", "355", "117", "933"], ["5 Mbps", "17", "39", "23", "356", "188", "933"],
        ["1 Mbps", "59", "40", "79", "363", "761", "935"], ["0.5 Mbps", "111", "41", "149", "372", "1,476", "938"],
        ["0.1 Mbps", "530", "49", "707", "445", "7,197", "961"]]
tb = table(s, 0.6, 1.75, 7.9, rows, [1.15, 1.1, 1.1, 1.1, 1.1, 1.2, 1.15], size=13, row_h=0.55,
           bold_cells={(1, 1), (2, 1), (3, 2), (4, 2), (5, 2), (1, 3), (2, 3), (3, 3), (4, 3), (5, 4),
                       (1, 5), (2, 5), (3, 5), (4, 6), (5, 6)})
tb.rows[0].height = In(0.75)
text(s, 0.6, 5.35, 7.9, 0.5, [{"text": "Calculated seconds to the target, seed 1, tuned OS-Fed. Bold = faster method.",
                               "size": 12, "color": MUTED}])
card(s, 0.6, 5.85, 7.9, 0.95, [{"text": "Checked with real emulated processes at 100 down / 1 up: formula error "
                                        "−0.36% (FedAvg) and −0.21% (OS-Fed).", "size": 14}],
     anchor=MSO_ANCHOR.MIDDLE)
stat(s, 8.85, 1.75, 3.85, "34–40 s vs 59–66 s", "OS-Fed vs FedAvg to 40% at 1 Mbps upload, all 3 seeds", color=OS,
     big_size=26, h=1.65)
card(s, 8.85, 3.6, 3.85, 3.2, [
    {"text": "FedAvg slows in proportion to its upload; OS-Fed hardly changes", "bullet": True, "size": 14},
    {"text": "48.3% target: FedAvg faster down to 0.5 Mbps (tie for seed 2)", "bullet": True, "size": 14},
    {"text": "ResNet-18: OS-Fed first at 0.5 Mbps and below", "bullet": True, "size": 14},
    {"text": "Above OS-Fed's best accuracy only FedAvg arrives", "bullet": True, "size": 14}])

# ---------------------------------------------------------------- 17. Slow clients and validation
s = content_slide("Slow clients and validation of the time model",
                  "Two slow clients cost almost as much as five; the formula matches real emulated runs",
                  notes=(
    "Left: slow clients. Because the server waits for the slowest client, two clients that are 2 times slower cost "
    "almost as much as five. OS-Fed suffers more, because the slowdown also applies to the snapshot. Right: we checked "
    "the time formula against seven emulated runs with real processes; it was within 1.5 percent in all seven. "
    "Predicting one run from another run's compute times was less accurate, 3 to 39 percent, because timing varies on "
    "the shared VM, so our tables are calculations for the logged GPU times. All automatic tests pass."))
column_chart(s, 0.6, 1.65, 6.9, 5.15, ["None", "2 clients\n2× slower", "5 clients\n2× slower", "2 clients\n4× slower",
                                       "5 clients\n4× slower"],
             [("FedAvg", (2.2, 4.4, 4.4, 8.9, 8.9), FED), ("OS-Fed, tuned", (3.8, 7.1, 7.3, 14.2, 14.5), OS)],
             title="Small CNN: mean round time (s) with slow clients", name="Chart slow clients", gap=60)
stat(s, 7.8, 1.65, 2.35, "≤ 1.5%", "formula error, 7 emulated runs", color=GOOD, big_size=30, h=1.55)
stat(s, 10.35, 1.65, 2.35, "3–39%", "when one run predicts another", color=OS, big_size=30, h=1.55)
card(s, 7.8, 3.4, 4.9, 3.4, [
    {"text": "OS-Fed suffers more from slow clients: the slowdown also hits the snapshot", "bullet": True,
     "size": 14},
    {"text": "Tables are calculations for the logged GPU times, not forecasts for other machines", "bullet": True,
     "size": 14},
    {"text": "On the CPU-only VM an OS-Fed round at 1 Mbps upload took 38 s vs 24 s for FedAvg", "bullet": True,
     "size": 14},
    {"text": "All automatic tests pass (FedAvg, OS-Fed, network, time model)", "bullet": True, "size": 14}])

# ---------------------------------------------------------------- 18. Paper vs this work
s = content_slide("Original paper vs. this work",
                  "ResNet-18 on CIFAR-10; absolute accuracies are not comparable across the two setups",
                  notes=(
    "Here we compare with the paper. The upload size matches. The accuracy does not: the paper reports 47.6 percent "
    "for FedAvg and 44.9 for OS-Fed, a gap of 2.7 points; we get 66.8 and 28.5. Our FedAvg is also far above theirs, so "
    "the setups differ in ways we could not identify. We did not beat the paper's OS-Fed result. The highlighted rows "
    "are what we added: total traffic, limited bandwidth, slow uploads, slow clients, and the snapshot settings."))
rows = [["", "OS-Fed paper (CVPR 2026)", "This work"], ["FedAvg accuracy", "47.6%", "66.8%"],
        ["OS-Fed accuracy", "44.9%", "28.5% (tuned)"], ["Gap to FedAvg", "2.7 points", "38.3 points"],
        ["OS-Fed upload per round", "0.12 MB", "0.129 MB  (matches)"],
        ["Error compensation", "Helps", "Unstable (CNN, 4 runs)"],
        ["Traffic counted", "Upload", "Upload and download"],
        ["Limited bandwidth, delay", "Not found", "Emulated and calculated"],
        ["Slow upload only", "Not found", "Emulated and calculated"],
        ["Slow clients", "Not found", "Emulated and calculated"],
        ["Noise scale and L-BFGS steps", "Not found", "Tested, improved"]]
table(s, 0.6, 1.7, 8.3, rows, [3.0, 2.5, 2.8], size=14, row_h=0.46, align_right_from=9,
      highlight_rows=(6, 7, 8, 9, 10))
card(s, 9.2, 1.7, 3.5, 5.1, [
    {"text": "Possible reasons for the gap", "size": 16, "bold": True, "color": NAVY, "space": 8},
    {"text": "Unreported optimizer settings", "bullet": True, "size": 14},
    {"text": "Our shorter ResNet-18 training (30 × 2)", "bullet": True, "size": 14},
    {"text": "Error compensation did not work for us", "bullet": True, "size": 14},
    {"text": "An error in our code that our tests do not reveal", "bullet": True, "size": 14},
    {"text": "No public OS-Fed code exists to compare with", "bullet": True, "size": 14}])

# ---------------------------------------------------------------- 19. Conclusion
s = dark_slide(notes=(
    "To conclude. OS-Fed makes the upload tiny, 169 to 3,457 times smaller, but accuracy stayed 14.7 points below "
    "FedAvg on the CNN and 38.3 on ResNet-18. Our tuned start recovered 8.8 points at no extra upload. OS-Fed only "
    "reached moderate accuracy first when the upload was slow. Our limits: one dataset and split, one seed for ResNet-18, "
    "only FedAvg as a baseline, a shorter ResNet-18 training, emulated networks, and no privacy study. Future work: "
    "compress the download, send several snapshots for larger models, and find a stable error compensation."))
text(s, 0.7, 0.5, 12, 0.8, [{"text": "Conclusion", "size": 36, "bold": True, "color": WHITE}])
concl = [("169× – 3,457×", "smaller upload, independent of the model size"),
         ("−14.7 / −38.3", "points behind FedAvg (CNN, 3 seeds / ResNet-18)"),
         ("+8.8 points", "from our tuned start, at no extra upload"),
         ("Slow uploads", "the one case where OS-Fed reaches moderate accuracy first")]
for i, (a, b) in enumerate(concl):
    x = 0.7 + i * 3.05
    card(s, x, 1.45, 2.85, 2.0, [{"text": a, "size": 24, "bold": True, "color": "F4A261", "space": 6},
                                 {"text": b, "size": 14, "color": WHITE}], fill="16385A", anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.7, 3.75, 5.9, 0.45, [{"text": "Limitations", "size": 18, "bold": True, "color": WHITE}])
text(s, 0.7, 4.2, 5.9, 2.6, [{"text": t, "bullet": True, "size": 14, "color": WHITE, "space": 4} for t in
                             ["One dataset and one data split",
                              "ResNet-18 and initial + EC: one seed; ResNet-18 30 × 2 instead of 100 × 5",
                              "Compared only with FedAvg; client weighting differs",
                              "Networks emulated on one machine; privacy not evaluated"]])
text(s, 6.9, 3.75, 5.8, 0.45, [{"text": "Future work", "size": 18, "bold": True, "color": WHITE}])
text(s, 6.9, 4.2, 5.8, 2.6, [{"text": t, "bullet": True, "size": 14, "color": WHITE, "space": 4} for t in
                             ["Compress the download as well (half or more of the traffic)",
                              "Send several snapshots for larger models such as ResNet-18",
                              "Find a stable error compensation, e.g. with a limit on the stored error"]])
footer(s, dark=True)

# ---------------------------------------------------------------- 20. Thank you
s = dark_slide(notes="Thank you. We are happy to answer your questions.")
text(s, 0.7, 2.2, 12, 1.2, [{"text": "Thank you", "size": 54, "bold": True, "color": WHITE,
                             "align": PP_ALIGN.CENTER}])
text(s, 0.7, 3.45, 12, 0.6, [{"text": "Questions?", "size": 28, "color": "F4A261", "align": PP_ALIGN.CENTER}])
text(s, 0.7, 4.6, 12, 0.5, [{"text": "Code, configurations and logs: github.com/AfiaaAziz/OS-Fed", "size": 16,
                             "color": ICE, "align": PP_ALIGN.CENTER}])
text(s, 0.7, 5.1, 12, 0.5, [{"text": "Afia Aziz (Roll No. 231561)  ·  Muhammad Bilal", "size": 15,
                             "color": ICE, "align": PP_ALIGN.CENTER}])
footer(s, dark=True)

prs.core_properties.title = "One Snapshot or a Full Model? OS-Fed vs FedAvg"
prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
