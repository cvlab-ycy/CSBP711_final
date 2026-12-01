"""Editable PowerPoint version of the report figures: one figure per slide, native charts, shapes and a table,
drawn at the final print size (3.5 in or 7.16 in wide) with 8 pt Times New Roman, from the same numbers file as the report PNGs.

Usage: python -I build_figures_pptx.py REPORT_FIGS_JSON TEST_NPZ OUT_PPTX
"""
import copy, io, json, sys
from pathlib import Path

import numpy as np
from lxml import etree
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION, XL_TICK_MARK
from pptx.enum.dml import MSO_LINE_DASH_STYLE, MSO_PATTERN
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

DATA = json.load(open(sys.argv[1]))
TEST, OUT = Path(sys.argv[2]), Path(sys.argv[3])
FONT, PT = 'Times New Roman', 8
INK, GRID, WHITE = RGBColor(0, 0, 0), RGBColor(0xD0, 0xD0, 0xD0), RGBColor(255, 255, 255)
MODELS = ['cnn', 'full', 'small_lkp', 'no_lkp']
LABEL = {'cnn': 'A1 CNN', 'full': 'LSNet 7×7', 'small_lkp': 'LSNet 3×3', 'no_lkp': 'LSNet no LKP'}
HEX = {'cnn': '6B6B68', 'full': '2A78D6', 'small_lkp': 'EB6834', 'no_lkp': '1BAF7A'}
COLOR = {k: RGBColor.from_string(v) for k, v in HEX.items()}
MARK = {'cnn': XL_MARKER_STYLE.SQUARE, 'full': XL_MARKER_STYLE.CIRCLE, 'small_lkp': XL_MARKER_STYLE.TRIANGLE, 'no_lkp': XL_MARKER_STYLE.DIAMOND}
SHAPE = {'cnn': MSO_SHAPE.RECTANGLE, 'full': MSO_SHAPE.OVAL, 'small_lkp': MSO_SHAPE.ISOSCELES_TRIANGLE, 'no_lkp': MSO_SHAPE.DIAMOND}
PATTERN = {'cnn': None, 'full': MSO_PATTERN.WIDE_UPWARD_DIAGONAL, 'small_lkp': MSO_PATTERN.PERCENT_20, 'no_lkp': MSO_PATTERN.DIAGONAL_CROSS}
C = 'http://schemas.openxmlformats.org/drawingml/2006/chart'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
OX, OY = 0.8, 1.35          # where the figure's top-left corner sits on the slide (inches)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def signed(v, nd=2):
    return f'{v:+.{nd}f}'.replace('-', '−')


def el(tag, **attrs):
    ns, name = tag.split(':')
    e = etree.SubElement(etree.Element('dummy'), f'{{{C if ns == "c" else A}}}{name}')
    for k, v in attrs.items():
        e.set(k, str(v))
    return e


def sub(parent, tag, text=None, **attrs):
    e = el(tag, **attrs)
    parent.append(e)
    if text is not None:
        e.text = str(text)
    return e


def text(slide, x, y, w, h, s, size=PT, bold=False, align='l', anchor='m', color=INK, name=None, absolute=False):
    """Text box. x, y are figure coordinates in inches unless absolute."""
    ox, oy = (0, 0) if absolute else (OX, OY)
    tb = slide.shapes.add_textbox(Inches(ox + x), Inches(oy + y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = absolute
    tf.vertical_anchor = {'t': MSO_ANCHOR.TOP, 'm': MSO_ANCHOR.MIDDLE, 'b': MSO_ANCHOR.BOTTOM}[anchor]
    for k, line in enumerate(s.split('\n')):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = {'l': PP_ALIGN.LEFT, 'c': PP_ALIGN.CENTER, 'r': PP_ALIGN.RIGHT}[align]
        r = p.add_run(); r.text = line
        r.font.name, r.font.size, r.font.bold = FONT, Pt(size), bold
        r.font.color.rgb = color
    if name:
        tb.name = name
    return tb


def label(slide, x, yc, s, align='l', bold=False, w=1.6, name=None):
    """One-line 8 pt label whose vertical centre is at yc. x is the left, centre or right edge according to align."""
    left = {'l': x, 'c': x - w / 2, 'r': x - w}[align]
    return text(slide, left, yc - 0.075, w, 0.15, s, bold=bold, align=align, name=name)


def rect(slide, x, y, w, h, fill=None, line=None, lw=0.5, shape=MSO_SHAPE.RECTANGLE, name=None, dash=False, alpha=None):
    sp = slide.shapes.add_shape(shape, Inches(OX + x), Inches(OY + y), Inches(w), Inches(h))
    sp.shadow.inherit = False
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid(); sp.fill.fore_color.rgb = fill
        if alpha is not None:
            clr = sp.fill._xPr.find(qn('a:solidFill')).find(qn('a:srgbClr'))
            a = etree.SubElement(clr, qn('a:alpha')); a.set('val', str(int(alpha * 100000)))
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line; sp.line.width = Pt(lw)
        if dash:
            sp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if name:
        sp.name = name
    return sp


def line(slide, x1, y1, x2, y2, color=INK, lw=0.6, dash=False, name=None):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(OX + x1), Inches(OY + y1), Inches(OX + x2), Inches(OY + y2))
    ln.line.color.rgb = color; ln.line.width = Pt(lw)
    if dash:
        ln.line.dash_style = MSO_LINE_DASH_STYLE.ROUND_DOT
    if name:
        ln.name = name
    return ln


def header(slide, title, size_note, caption):
    text(slide, 0.5, 0.3, 12.3, 0.35, title, size=16, bold=True, anchor='t', absolute=True, name='Slide title')
    text(slide, 0.5, 0.72, 12.3, 0.45, size_note, size=11, anchor='t', absolute=True, name='How to use')
    return caption


def caption_box(slide, y_fig_bottom, w, s):
    text(slide, OX, OY + y_fig_bottom + 0.25, max(w, 6.5), 1.6, s, size=11, anchor='t', absolute=True, name='Caption (not part of the figure)')


# ------------------------------------------------------------------ chart helpers
def style_axis(axis, title=None, gridlines=False, lo=None, hi=None, major=None, labels=True, ticks=True, low=False, line_visible=True):
    axis.has_major_gridlines = gridlines
    if gridlines:
        axis.major_gridlines.format.line.color.rgb = GRID
        axis.major_gridlines.format.line.width = Pt(0.4)
    axis.format.line.color.rgb = INK
    axis.format.line.width = Pt(0.6)
    if not line_visible:
        axis.format.line.fill.background()
    axis.major_tick_mark = XL_TICK_MARK.OUTSIDE if ticks else XL_TICK_MARK.NONE
    axis.minor_tick_mark = XL_TICK_MARK.NONE
    axis.tick_label_position = (XL_TICK_LABEL_POSITION.LOW if low else XL_TICK_LABEL_POSITION.NEXT_TO_AXIS) if labels else XL_TICK_LABEL_POSITION.NONE
    axis.tick_labels.font.size = Pt(PT); axis.tick_labels.font.name = FONT; axis.tick_labels.font.color.rgb = INK
    if lo is not None:
        axis.minimum_scale = lo
    if hi is not None:
        axis.maximum_scale = hi
    if major is not None:
        axis.major_unit = major
    if title:
        axis.has_title = True
        tf = axis.axis_title.text_frame
        tf.text = title
        r = tf.paragraphs[0].runs[0]
        r.font.size, r.font.name, r.font.bold = Pt(PT), FONT, False
        r.font.color.rgb = INK
    else:
        axis.has_title = False


def add_chart(slide, kind, chart_data, frame, plot, name):
    """frame and plot are (x, y, w, h) in figure inches. The inner plot area is pinned with a manual layout,
    so data coordinates map to known slide positions."""
    fx, fy, fw, fh = frame
    gf = slide.shapes.add_chart(kind, Inches(OX + fx), Inches(OY + fy), Inches(fw), Inches(fh), chart_data)
    gf.name = name
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = False
    ch.font.size, ch.font.name = Pt(PT), FONT
    cs = ch._chartSpace
    chart_el = cs.find(qn('c:chart'))
    atd = chart_el.find(qn('c:autoTitleDeleted'))
    if atd is None:
        atd = el('c:autoTitleDeleted', val=1); chart_el.insert(0, atd)
    atd.set('val', '1')
    pa = chart_el.find(qn('c:plotArea'))
    old = pa.find(qn('c:layout'))
    if old is not None:
        pa.remove(old)
    lay = el('c:layout'); ml = sub(lay, 'c:manualLayout')
    sub(ml, 'c:layoutTarget', val='inner'); sub(ml, 'c:xMode', val='edge'); sub(ml, 'c:yMode', val='edge')
    px, py, pw, ph = plot
    for k, v in (('x', (px - fx) / fw), ('y', (py - fy) / fh), ('w', pw / fw), ('h', ph / fh)):
        sub(ml, f'c:{k}', val=f'{v:.5f}')
    pa.insert(0, lay)
    sp = el('c:spPr'); sub(sp, 'a:noFill'); ln = sub(sp, 'a:ln'); sub(ln, 'a:noFill')     # transparent chart background
    chart_el.addnext(sp)
    for e in pa.iter(qn('c:axId'), qn('c:crossAx')):                                    # python-pptx writes negative ids, the schema wants unsigned
        e.set('val', str(abs(int(e.get('val')))))
    return ch


def error_bars(series, plus, minus, hexcolor, direction=None, width_pt=0.7):
    """Custom error bars (python-pptx has no API for them). Inserted where the schema expects them."""
    ser = series._element
    eb = el('c:errBars')
    if direction:
        sub(eb, 'c:errDir', val=direction)
    sub(eb, 'c:errBarType', val='both'); sub(eb, 'c:errValType', val='cust'); sub(eb, 'c:noEndCap', val=0)
    for tag, vals in (('c:plus', plus), ('c:minus', minus)):
        lit = sub(sub(eb, tag), 'c:numLit')
        sub(lit, 'c:formatCode', 'General'); sub(lit, 'c:ptCount', val=len(vals))
        for k, v in enumerate(vals):
            sub(sub(lit, 'c:pt', idx=k), 'c:v', repr(float(v)))
    sp = sub(eb, 'c:spPr'); ln = sub(sp, 'a:ln', w=int(width_pt * 12700))
    sub(sub(ln, 'a:solidFill'), 'a:srgbClr', val=hexcolor)
    anchor = ser.find(qn('c:cat')) if ser.find(qn('c:cat')) is not None else ser.find(qn('c:xVal'))
    anchor.addprevious(eb)


def style_marker_series(series, key, size=5, line_pt=1.1, with_line=True):
    series.smooth = False
    if with_line:
        series.format.line.color.rgb = COLOR[key]; series.format.line.width = Pt(line_pt)
    series.marker.style = MARK[key]; series.marker.size = size
    series.marker.format.fill.solid(); series.marker.format.fill.fore_color.rgb = COLOR[key]
    series.marker.format.line.color.rgb = COLOR[key]; series.marker.format.line.width = Pt(0.9)


def hollow_points(series, key, claims):
    """Hollow marker where the claim rule is not met."""
    for k, ok in enumerate(claims):
        if ok:
            continue
        m = series.points[k].marker
        m.style = MARK[key]; m.size = series.marker.size
        m.format.fill.solid(); m.format.fill.fore_color.rgb = WHITE
        m.format.line.color.rgb = COLOR[key]; m.format.line.width = Pt(0.9)
    for dpt in series._element.findall(qn('c:dPt')):
        if dpt.find(qn('c:bubble3D')) is None:
            dpt.find(qn('c:marker')).addnext(el('c:bubble3D', val=0))


def legend_marker(slide, x, yc, key=None, filled=True, with_line=True, shape=None, color=None):
    col = color or COLOR[key]
    if with_line:
        line(slide, x, yc, x + 0.26, yc, color=col, lw=1.1, name='Legend line')
    s = 0.075
    rect(slide, x + (0.13 if with_line else 0.04) - s / 2, yc - s / 2, s, s, fill=col if filled else WHITE, line=col, lw=0.9,
         shape=shape or SHAPE[key], name='Legend marker')
    return x + (0.26 if with_line else 0.08)


def panel_label(slide, xc, y, s):
    text(slide, xc - 0.3, y, 0.6, 0.15, s, align='c', name=f'Panel label {s}')


# ================================================================== Fig. 1
W, H = 7.16, 2.4
s = prs.slides.add_slide(BLANK)
cap = header(s, 'Fig. 1. Robustness curves', 'Final size 7.16 in × 2.4 in (two IEEE columns). All text 8 pt Times New Roman. '
             'Every chart, marker, label and legend item is a native PowerPoint object: click to edit, right-click a chart and choose Edit Data to change values. '
             'Data: reports/fmnist_summary.csv and reports/fav_summary.csv.',
             'Fig. 1. Robustness curves, mean over five seeds. (a) Fashion-MNIST accuracy against the side of the black square. '
             '(b) Fashion-MNIST accuracy against Gaussian noise. Error bars in (a) and (b) are ±1 SD over seeds. (c) FakeAVCeleb clip AUC per '
             'DeeperForensics corruption type, averaged over its five levels. JPEG* is the benchmark’s pixelation operator.')
BOX = {'a': (0.062, 0.27, 0.215, 0.585), 'b': (0.348, 0.27, 0.215, 0.585), 'c': (0.635, 0.27, 0.36, 0.585)}
PLOT = {k: (W * x0, H * (1 - y0 - h), W * w, H * h) for k, (x0, y0, w, h) in BOX.items()}
for key, lo, hi, xt in (('a', 30, 100, 'Square side (px)'), ('b', 0, 100, 'Noise σ')):
    d = DATA['fig1'][key]
    cd = CategoryChartData(); cd.categories = [str(v) for v in d['x']]
    for m in MODELS:
        cd.add_series(LABEL[m], d['series'][m]['mean'])
    px, py, pw, ph = PLOT[key]
    ch = add_chart(s, XL_CHART_TYPE.LINE_MARKERS, cd, (px - 0.44, py - 0.08, pw + 0.5, ph + 0.52), PLOT[key], f'Fig 1({key}) line chart')
    for m, ser in zip(MODELS, ch.plots[0].series):
        style_marker_series(ser, m, size=4)
        error_bars(ser, d['series'][m]['sd'], d['series'][m]['sd'], HEX[m])
    style_axis(ch.value_axis, 'Test accuracy (%)', gridlines=True, lo=lo, hi=hi, major=20)
    style_axis(ch.category_axis, xt)
    panel_label(s, px + pw / 2, H - 0.18, f'({key})')
d = DATA['fig1']['c']
cd = CategoryChartData(); cd.categories = ['CS', 'CC', 'BW', 'VC', 'JPEG*', 'GB', 'GNC']
for m in MODELS:
    cd.add_series(LABEL[m], d['series'][m])
px, py, pw, ph = PLOT['c']
ch = add_chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, cd, (px - 0.44, py - 0.08, pw + 0.5, ph + 0.52), PLOT['c'], 'Fig 1(c) bar chart')
ch.plots[0].gap_width = 25; ch.plots[0].overlap = -8
for m, ser in zip(MODELS, ch.plots[0].series):
    if PATTERN[m] is None:
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = COLOR[m]
    else:
        ser.format.fill.patterned(); ser.format.fill.pattern = PATTERN[m]
        ser.format.fill.fore_color.rgb = WHITE; ser.format.fill.back_color.rgb = COLOR[m]
    ser.format.line.fill.background()
    ser.invert_if_negative = False
YLO, YHI = 50, 92
style_axis(ch.value_axis, 'Clip AUC (%)', gridlines=True, lo=YLO, hi=YHI, major=10)
style_axis(ch.category_axis, 'Corruption type')
for edge in (3, 4):
    line(s, px + pw * edge / 7, py, px + pw * edge / 7, py + ph, color=RGBColor(0x44, 0x44, 0x44), lw=0.6, dash=True, name='Group separator')
for k, t in ((1.5, 'Edges kept'), (3.5, 'Codec'), (5.5, 'Fine detail removed')):
    label(s, px + pw * k / 7, py + ph * (YHI - 90.3) / (YHI - YLO), t, align='c', w=1.4, name='Group label')
panel_label(s, px + pw / 2, H - 0.18, '(c)')
x = 1.35
for m in MODELS:
    x = legend_marker(s, x, 0.11, m) + 0.05
    sw = rect(s, x, 0.065, 0.26, 0.09, fill=COLOR[m], name='Legend swatch')
    if PATTERN[m] is not None:
        sw.fill.patterned(); sw.fill.pattern = PATTERN[m]; sw.fill.fore_color.rgb = WHITE; sw.fill.back_color.rgb = COLOR[m]
    label(s, x + 0.32, 0.11, LABEL[m], w=0.9, name='Legend text')
    x += 0.32 + {'cnn': 0.55, 'full': 0.72, 'small_lkp': 0.72, 'no_lkp': 0.85}[m]
caption_box(s, H, W, cap)

# ================================================================== Fig. 2
W, H = 3.5, 2.0
s = prs.slides.add_slide(BLANK)
cap = header(s, 'Fig. 2. H1 on Fashion-MNIST: occlusion size, and the 16 px contrast by seed',
             'Final size 3.5 in × 2.0 in (one IEEE column). All text 8 pt Times New Roman. Zoom in to edit. '
             'Filled marker = the claim rule is met (95% interval excludes 0 and at least 4 of 5 seeds share the sign). Hollow marker = not met. '
             'Data: reports/fmnist_contrasts.csv.',
             'Fig. 2. H1 on Fashion-MNIST. (a) Accuracy of the 7×7 model minus each comparator against the side of the black square, with paired '
             '95% bootstrap intervals. Filled markers meet the claim rule (interval excludes 0 and at least 4 of 5 seeds share the sign). Hollow '
             'markers do not. (b) The 16-px contrast against 3×3 for each training seed. The band is the 95% interval over test images, [1.89, 2.74].')
da, db = DATA['fig2']['a'], DATA['fig2']['b']
PA = (W * 0.125, H * (1 - 0.335 - 0.48), W * 0.385, H * 0.48)
PB = (W * 0.675, H * (1 - 0.335 - 0.48), W * 0.315, H * 0.48)
cd = CategoryChartData(); cd.categories = da['x_labels']
for comp in ('small_lkp', 'no_lkp'):
    cd.add_series({'small_lkp': 'vs 3×3', 'no_lkp': 'vs no LKP'}[comp], da['series'][comp]['d'])
ch = add_chart(s, XL_CHART_TYPE.LINE_MARKERS, cd, (0.0, PA[1] - 0.08, PA[0] + PA[2] + 0.06, PA[3] + 0.52), PA, 'Fig 2(a) line chart')
for comp, ser in zip(('small_lkp', 'no_lkp'), ch.plots[0].series):
    v = da['series'][comp]
    style_marker_series(ser, comp, size=5)
    hollow_points(ser, comp, v['claim'])
    error_bars(ser, [h - d_ for h, d_ in zip(v['hi'], v['d'])], [d_ - l for l, d_ in zip(v['lo'], v['d'])], HEX[comp])
style_axis(ch.value_axis, '7×7 minus comparator (pp)', gridlines=True, lo=-2, hi=6, major=2)
style_axis(ch.category_axis, 'Square side (px)', low=True)
panel_label(s, PA[0] + PA[2] / 2, H - 0.18, '(a)')
cd = CategoryChartData(); cd.categories = [str(v) for v in db['seed_ids']]
cd.add_series('7×7 − 3×3 at 16 px', db['seeds'])
BLO, BHI = -10, 15
band_y = PB[1] + PB[3] * (BHI - db['ci'][1]) / (BHI - BLO)
rect(s, PB[0], band_y, PB[2], PB[3] * (db['ci'][1] - db['ci'][0]) / (BHI - BLO), fill=COLOR['small_lkp'], alpha=0.3, name='95% interval over test images (band)')
ch = add_chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, cd, (PB[0] - 0.42, PB[1] - 0.08, PB[2] + 0.46, PB[3] + 0.52), PB, 'Fig 2(b) bar chart')
ch.plots[0].gap_width = 60
ser = ch.plots[0].series[0]
ser.format.fill.solid(); ser.format.fill.fore_color.rgb = COLOR['small_lkp']; ser.format.line.fill.background(); ser.invert_if_negative = False
style_axis(ch.value_axis, '7×7 − 3×3 at 16 px (pp)', gridlines=True, lo=BLO, hi=BHI, major=5)
style_axis(ch.category_axis, 'Training seed', low=True)
kmax, kmin = int(np.argmax(db['seeds'])), int(np.argmin(db['seeds']))
ymap = lambda v: PB[1] + PB[3] * (BHI - v) / (BHI - BLO)
label(s, PB[0] + PB[2] * (kmax + 0.5) / 5 + 0.09, ymap(db['seeds'][kmax]) + 0.06, signed(db['seeds'][kmax], 1), w=0.4, name='Largest seed value')
label(s, PB[0] + PB[2] * (kmin + 0.5) / 5 - 0.09, ymap(db['seeds'][kmin]) - 0.06, signed(db['seeds'][kmin], 1), align='r', w=0.4, name='Smallest seed value')
panel_label(s, PB[0] + PB[2] / 2, H - 0.18, '(b)')
x = 0.22
for comp, t, wd in (('small_lkp', 'vs 3×3', 0.42), ('no_lkp', 'vs no LKP', 0.6)):
    x = legend_marker(s, x, 0.1, comp) + 0.04
    label(s, x, 0.1, t, w=wd, name='Legend text'); x += wd + 0.08
for filled, t, wd in ((True, 'Claim rule met', 0.78), (False, 'Not met', 0.45)):
    x = legend_marker(s, x, 0.1, filled=filled, with_line=False, shape=MSO_SHAPE.OVAL, color=INK) + 0.04
    label(s, x, 0.1, t, w=wd, name='Legend text'); x += wd + 0.08
caption_box(s, H, W, cap)

# ================================================================== Fig. 3
W, H = 3.5, 1.98
s = prs.slides.add_slide(BLANK)
d3 = DATA['fig3']
cap = header(s, 'Fig. 3. Where the square is and what each kernel sees',
             'Final size 3.5 in × 1.98 in (one IEEE column). All text 8 pt Times New Roman. Zoom in to edit. '
             'The four images are pictures of the real test image with the study’s square. The orange and blue cells, the dashed outlines, '
             'the legend and the table are editable shapes. Data: per-image test scores and reports/fmnist_contrasts.csv.',
             'Fig. 3. Where the square is and what each kernel sees. Fashion-MNIST test image 1264 (a bag) with the squares used in the study (dashed outline). '
             'The grid is the 14×14 feature map on which the first LKP runs. In an orange (blind) cell a 3×3 window contains only the square. In a blue cell a 7×7 window does too. Cells are nominal 2×2-px areas, because earlier layers already mix neighbouring pixels. A cell is covered only if all four of its pixels are black, and windows are clipped at the image border. The 16-px square starts on an odd row, so it fully covers only seven cell rows and a 7×7 window fits inside it along one row. The rows give the blind-cell counts, the seeds (of 5) that classify this image correctly, and the Fig. 2(a) contrast against 3×3 over all test images (bold: claim rule met). '
             'The image was chosen by geometry before any prediction was inspected.')
Xt = np.load(TEST, allow_pickle=False)['x_test'].reshape(-1, 28, 28)
PW, X0, GAP, TOP, ROW0, ROWH = 0.168, 0.305, 0.008, 0.80, 0.415, 0.088
side = W * PW; ptop = H * (1 - TOP)
SC = 40
for n, size in enumerate((4, 8, 12, 16)):
    p = d3['panels'][str(size)]
    r, c_ = p['square_row_col']
    img = Xt[d3['test_index']].copy(); img[r:r + size, c_:c_ + size] = 0
    im = Image.fromarray(img).resize((28 * SC, 28 * SC), Image.NEAREST).convert('RGB')
    dr = ImageDraw.Draw(im)
    for g in range(0, 29, 2):
        dr.line([(g * SC, 0), (g * SC, 28 * SC)], fill=(138, 138, 138), width=2); dr.line([(0, g * SC), (28 * SC, g * SC)], fill=(138, 138, 138), width=2)
    buf = io.BytesIO(); im.save(buf, 'PNG'); buf.seek(0)
    px = W * (X0 + n * (PW + GAP))
    pic = s.shapes.add_picture(buf, Inches(OX + px), Inches(OY + ptop), Inches(side), Inches(side)); pic.name = f'Test image with {size} px square'
    pic.line.color.rgb = INK; pic.line.width = Pt(0.5)
    u = side / 28
    for i, j in p['blind_3x3_cells']:
        rect(s, px + (2 * j + 0.2) * u, ptop + (2 * i + 0.2) * u, 1.6 * u, 1.6 * u, fill=COLOR['small_lkp'], name='Cell blind to 3×3')
    for i, j in p['blind_7x7_cells']:
        rect(s, px + (2 * j + 0.2) * u, ptop + (2 * i + 0.2) * u, 1.6 * u, 1.6 * u, fill=COLOR['full'], line=WHITE, lw=0.5, name='Cell blind to 7×7')
    rect(s, px + c_ * u, ptop + r * u, size * u, size * u, line=WHITE, lw=0.7, dash=True, name=f'{size} px square outline')
    label(s, px + side / 2, ptop - 0.09, f'{size} px', align='c', w=0.6, name='Panel title')
label(s, W * X0 - 0.04, ptop + side / 2, 'Square side', align='r', w=0.9, name='Row title')
rows = [d3['row_labels'][k:k + 1] + [v(d3['panels'][str(z)]) for z in (4, 8, 12, 16)] for k, v in enumerate((
    lambda p: str(p['blind_3x3']), lambda p: str(p['blind_7x7']), lambda p: f"{p['correct']['full']}/5",
    lambda p: f"{p['correct']['small_lkp']}/5", lambda p: signed(p['gain_vs_3x3'])))]
tw = [W * (X0 - GAP / 2) - 0.0175] + [W * (PW + GAP)] * 4
gt = s.shapes.add_table(5, 5, Inches(OX + 0.0175), Inches(OY + H * (1 - ROW0) - H * ROWH / 2), Inches(sum(tw)), Inches(H * ROWH * 5))
gt.name = 'Numbers table'
tbl = gt.table
tblPr = tbl._tbl.tblPr
for a in ('bandRow', 'firstRow'):
    tblPr.set(a, '0')
sid = tblPr.find(qn('a:tableStyleId'))
if sid is None:
    sid = etree.SubElement(tblPr, qn('a:tableStyleId'))
sid.text = '{2D5ABB26-0587-4C30-8999-92F81FD0307C}'     # No Style, No Grid
for j, wv in enumerate(tw):
    tbl.columns[j].width = Inches(wv)
for i, row in enumerate(rows):
    tbl.rows[i].height = Inches(H * ROWH)
    for j, val in enumerate(row):
        cell = tbl.cell(i, j)
        cell.margin_left = cell.margin_right = cell.margin_top = cell.margin_bottom = 0
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.background()
        p_ = cell.text_frame.paragraphs[0]; p_.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r_ = p_.add_run(); r_.text = val
        r_.font.name, r_.font.size, r_.font.color.rgb = FONT, Pt(PT), INK
        r_.font.bold = bool(i == 4 and j > 0 and d3['panels'][str((4, 8, 12, 16)[j - 1])]['claim'])
x = 0.52
for key, t, wd in (('small_lkp', '3×3 window sees only the square', 1.62), ('full', '7×7 window too', 0.8)):
    rect(s, x, 0.065, 0.09, 0.09, fill=COLOR[key], name='Legend swatch')
    label(s, x + 0.14, 0.11, t, w=wd, name='Legend text'); x += 0.14 + wd + 0.1
caption_box(s, H, W, cap)

# ================================================================== Fig. 4
W, H = 3.5, 2.9
s = prs.slides.add_slide(BLANK)
d4 = DATA['fig4']
cap = header(s, 'Fig. 4. H2 to H4 and the mean over all corrupted conditions',
             'Final size 3.5 in × 2.9 in (one IEEE column). All text 8 pt Times New Roman. Zoom in to edit. '
             'The points and intervals are one native scatter chart with horizontal error bars (three series: vs 3×3, vs no LKP, vs CNN). '
             'Row labels and the Δ and Seeds columns are text boxes aligned with the rows. Data: reports/fmnist_contrasts.csv and reports/fav_contrasts.csv.',
             'Fig. 4. H2 to H4 and the mean over all corrupted conditions: 7×7 minus comparator with paired 95% bootstrap intervals, in pp for Fashion-MNIST (FMNIST) '
             'and AUC points for FakeAVCeleb (FAV). Marker shape and colour name the comparator as in Fig. 1 (triangle 3×3, diamond no LKP, square CNN). Filled markers '
             'and bold values meet the claim rule. Δ is the difference, and Seeds counts the seeds sharing its sign. FAV differences are AUCs of seed-averaged clip scores (Sec. II-D), so they can differ slightly from differences of the Table I means.')
P4 = (W * 0.425, H * (1 - 0.128 - 0.74), W * 0.365, H * 0.74)
XLO, XHI = d4['x_range']; YB, YT = d4['y_range']          # matplotlib y runs downwards from YT (top) to YB (bottom)
allrows = [r for g in d4['groups'] for r in g['rows']]
xd = XyChartData()
order = ['small_lkp', 'no_lkp', 'cnn']
for comp in order:
    se = xd.add_series({'small_lkp': 'vs 3×3', 'no_lkp': 'vs no LKP', 'cnn': 'vs CNN'}[comp])
    for r in allrows:
        if r['comparator'] == comp:
            se.add_data_point(r['d'], -r['y'])
ch = add_chart(s, XL_CHART_TYPE.XY_SCATTER, xd, (P4[0] - 0.12, P4[1] - 0.05, P4[2] + 0.24, P4[3] + 0.5), P4, 'Fig 4 scatter chart with intervals')
for comp, ser in zip(order, ch.plots[0].series):
    rs = [r for r in allrows if r['comparator'] == comp]
    style_marker_series(ser, comp, size=5, with_line=False)
    ser.format.line.fill.background()
    hollow_points(ser, comp, [r['claim'] for r in rs])
    error_bars(ser, [r['hi'] - r['d'] for r in rs], [r['d'] - r['lo'] for r in rs], HEX[comp], direction='x', width_pt=1.0)
    ser._element.find(qn('c:errBars')).find(qn('c:noEndCap')).set('val', '1')
xax, yax = ch.category_axis, ch.value_axis
style_axis(xax, '7×7 minus comparator (pp or AUC points)', gridlines=True, lo=XLO, hi=XHI, major=2)
xax.tick_labels.number_format = '0'; xax.tick_labels.number_format_is_linked = False
style_axis(yax, None, gridlines=False, lo=-YB, hi=-YT, labels=False, ticks=False)
xax._element.find(qn('c:crosses')).set('val', 'min')
ymap = lambda y: P4[1] + P4[3] * (y - YT) / (YB - YT)
col = lambda f: P4[0] + P4[2] * f
XG, XL, XD, XS = -1.155, -0.80, 1.335, 1.565
for gi, g in enumerate(d4['groups']):
    y0 = g['rows'][0]['y']
    lines = [t for t in {'H2 Clean': 'H2\nClean', 'H3 Noise, vs CNN': 'H3\nNoise,\nvs CNN', 'H4 FAV, vs 3×3': 'H4\nFAV,\nvs 3×3', 'Mean of all': 'Mean\nof all'}[g['title']].split('\n')]
    text(s, col(XG), ymap(y0 - 0.5), 0.5, 0.13 * len(lines), '\n'.join(lines), bold=True, anchor='t', name='Group label')
    if gi:
        line(s, col(XG), ymap(y0 - 0.7), col(XS), ymap(y0 - 0.7), color=GRID, lw=0.5, name='Group separator')
    for r in g['rows']:
        label(s, col(XL), ymap(r['y']), r['label'], w=0.95, name='Row label')
        label(s, col(XD), ymap(r['y']), signed(r['d']), align='r', bold=r['claim'], w=0.5, name='Δ value')
        label(s, col(XS), ymap(r['y']), f"{r['same']}/5", align='r', bold=r['claim'], w=0.3, name='Seeds value')
label(s, col(XD) - 0.06 * P4[2], ymap(-1.05), 'Δ', align='r', w=0.3, name='Column header')
label(s, col(XS), ymap(-1.05), 'Seeds', align='r', w=0.4, name='Column header')
x = 1.02
for filled, t, wd in ((True, 'Claim rule met', 0.78), (False, 'Not met', 0.45)):
    x = legend_marker(s, x, 0.1, filled=filled, with_line=False, shape=MSO_SHAPE.OVAL, color=INK) + 0.04
    label(s, x, 0.1, t, w=wd, name='Legend text'); x += wd + 0.14
caption_box(s, H, W, cap)

prs.core_properties.author = 'CSBP711 group'
prs.core_properties.title = 'CSBP711 course project: editable report figures'
prs.save(OUT)
print('saved', OUT, '| slides', len(prs.slides))
