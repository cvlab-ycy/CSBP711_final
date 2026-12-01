"""Builds the CSBP711 course-project report (IEEE-style two-column .docx) with python-docx.

Every number below comes from reports/*.csv, selection.json, LIMITATIONS.md or the fav_data manifest
of the frozen study (project_robustness). Run: python build_report.py  (writes CSBP711_Project_Report.docx)
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
FIG = HERE.parent/'reports'/'report_fig1.png'
FIG2 = HERE.parent/'reports'/'report_fig2.png'
FIG3 = HERE.parent/'reports'/'report_fig3.png'
FIG4 = HERE.parent/'reports'/'report_fig4.png'
OUT = HERE/'CSBP711_Project_Report.docx'
FONT = 'Times New Roman'

doc = Document()
st = doc.styles['Normal']
st.font.name = FONT
st.font.size = Pt(10)
st.element.rPr.rFonts.set(qn('w:eastAsia'), FONT)
st.paragraph_format.space_after = Pt(0)
st.paragraph_format.space_before = Pt(0)
st.paragraph_format.line_spacing = 1.0

sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin, sec.bottom_margin = Inches(0.75), Inches(1.0)
sec.left_margin = sec.right_margin = Inches(0.625)


def set_cols(section, n):
    sp = section._sectPr
    cols = sp.find(qn('w:cols'))
    if cols is None:
        cols = OxmlElement('w:cols')
        sp.append(cols)
    cols.set(qn('w:num'), str(n))
    cols.set(qn('w:space'), '360')


def new_section(cols):
    s = doc.add_section(WD_SECTION.CONTINUOUS)
    set_cols(s, cols)
    return s


def runs(p, text, size=None, italic=False, bold=False, smallcaps=False):
    """Mini markup: **bold**, *italic*."""
    for part in re.split(r'(\*\*[^*]+\*\*|\*[^*]+\*)', text):
        if not part:
            continue
        b, i = bold, italic
        if part.startswith('**'):
            part, b = part[2:-2], True
        elif part.startswith('*'):
            part, i = part[1:-1], True
        r = p.add_run(part)
        r.bold, r.italic = b, i
        r.font.small_caps = smallcaps
        if size:
            r.font.size = Pt(size)
    return p


def para(text, indent=True, size=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=0, italic=False):
    p = doc.add_paragraph()
    p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.125)
    p.paragraph_format.space_after = Pt(after)
    return runs(p, text, size=size, italic=italic)


def heading(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    runs(p, text, smallcaps=True)


def subheading(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.keep_with_next = True
    runs(p, text, italic=True)


def cell_text(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, size=8):
    cell.text = ''
    p = cell.paragraphs[0]
    p.alignment = align
    runs(p, text, size=size, bold=bold)


def borders(table, top=True):
    """IEEE-style rules: top and bottom of table and under the header only."""
    tbl = table._tbl
    tblPr = tbl.tblPr
    b = OxmlElement('w:tblBorders')
    for edge, val in (('top', 'single'), ('left', 'nil'), ('bottom', 'single'), ('right', 'nil'),
                      ('insideH', 'nil'), ('insideV', 'nil')):
        e = OxmlElement(f'w:{edge}')
        e.set(qn('w:val'), val)
        if val == 'single':
            e.set(qn('w:sz'), '6')
            e.set(qn('w:color'), '000000')
        b.append(e)
    later = [e for e in tblPr if e.tag in (qn('w:shd'), qn('w:tblLayout'), qn('w:tblCellMar'), qn('w:tblLook'))]
    later[0].addprevious(b) if later else tblPr.append(b)


def rule_below(row):
    for c in row.cells:
        tcPr = c._tc.get_or_add_tcPr()
        tb = OxmlElement('w:tcBorders')
        e = OxmlElement('w:bottom')
        e.set(qn('w:val'), 'single')
        e.set(qn('w:sz'), '4')
        e.set(qn('w:color'), '000000')
        tb.append(e)
        tcPr.append(tb)


def shade(row, hexcolor='EEEEEE'):
    for c in row.cells:
        tcPr = c._tc.get_or_add_tcPr()
        if tcPr.find(qn('w:shd')) is not None:
            continue
        s = OxmlElement('w:shd')
        s.set(qn('w:val'), 'clear')
        s.set(qn('w:color'), 'auto')
        s.set(qn('w:fill'), hexcolor)
        tcPr.append(s)


def compact(table):
    for row in table.rows:
        trPr = row._tr.get_or_add_trPr()
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
    tblPr = table._tbl.tblPr
    m = OxmlElement('w:tblCellMar')
    for edge, w in (('top', 10), ('left', 50), ('bottom', 10), ('right', 50)):
        e = OxmlElement(f'w:{edge}')
        e.set(qn('w:w'), str(w))
        e.set(qn('w:type'), 'dxa')
        m.append(e)
    look = tblPr.find(qn('w:tblLook'))
    look.addprevious(m) if look is not None else tblPr.append(m)


def table_caption(label, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.keep_with_next = True
    runs(p, label, size=8, smallcaps=True)
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(2)
    p2.paragraph_format.keep_with_next = True
    runs(p2, text, size=8, smallcaps=True)


def make_table(header, rows, widths, first_align=WD_ALIGN_PARAGRAPH.LEFT, group_rows=(), rule_rows=()):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    borders(t)
    for j, h in enumerate(header):
        cell_text(t.rows[0].cells[j], h, bold=True, align=first_align if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
    rule_below(t.rows[0])
    for i, r in enumerate(rows, start=1):
        if i - 1 in group_rows:
            m = t.rows[i].cells[0].merge(t.rows[i].cells[-1])
            cell_text(m, r[0], bold=False, align=WD_ALIGN_PARAGRAPH.LEFT)
            m.paragraphs[0].runs[0].italic = True
            shade(t.rows[i])
            continue
        for j, v in enumerate(r):
            cell_text(t.rows[i].cells[j], v, align=first_align if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
        if i - 1 in rule_rows:
            rule_below(t.rows[i])
    for row in t.rows:
        for j, w in enumerate(widths):
            row.cells[j].width = Inches(w)
    compact(t)
    return t


# ---------------------------------------------------------------- title block (one column)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(6)
runs(p, 'Does Large-Kernel Perception Buy Robustness? LSNet Under Common Corruptions on Fashion-MNIST '
        'and Deepfake Face Frames', size=22)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
runs(p, '[Member 1]     [Member 2]     [Member 3]', size=11)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(10)
runs(p, '*CSBP711 Advanced Artificial Intelligence, UAE University, Fall 2026 — Course Project, '
        'Option 3: robustness and trustworthy AI*', size=9)

# ---------------------------------------------------------------- two-column body
new_section(2)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
p.paragraph_format.space_after = Pt(4)
runs(p, '*Abstract*—In our paper critique, the 7×7 large-kernel perception (LKP) of LSNet added no clean '
        'Fashion-MNIST accuracy once training was strong. We ask whether it buys robustness instead. LSNet-T with '
        '7×7, 3×3 and no LKP, and our Assignment 1 CNN, were trained by one tuned recipe (validation-only learning-'
        'rate search, five seeds, checkpoints frozen before testing) on Fashion-MNIST and on identity-disjoint '
        'FakeAVCeleb face frames, then tested under 15 and 35 common corruptions. LSNet beats the CNN on clean data '
        'and on colour, contrast and occlusion corruptions, but loses to it under noise, blur and pixelation. The '
        '7×7 kernel helps only under large occlusions on Fashion-MNIST and does not carry over to deepfake frames. '
        'Seed-to-seed differences in robustness are often larger than the differences between architectures.',
     size=9)

heading('I. Introduction and Research Question')
para('Face-deepfake detectors must be light, and they must keep working when videos are re-compressed, blurred or '
     'noisy [1]. LSNet [2] is a recent lightweight network whose 7×7 “large-kernel perception” (LKP) is claimed to '
     'help by seeing a wide area. The paper tests robustness only for whole models, so it is not known whether the '
     'large kernel itself makes a model more robust. For our thesis area, face-deepfake detection, that matters: a '
     'detector that is accurate on clean frames can still fail on uploaded video.')
para('Assignment 1 (A1) showed on Fashion-MNIST [3] that neighbourhoods matter: our small CNN’s 3.0 pp lead over '
     'an MLP became a deficit once pixels were shuffled. It did not say how large they should be. In the paper '
     'critique (A2) we re-ran LSNet on that pipeline. Its LS convolution uses the 7×7 depthwise LKP to generate '
     'weights that a dynamic 3×3 aggregation then applies. Under the A1 protocol LKP was worth 0.4–0.7 pp, but '
     'under a literature-style recipe the gain vanished (7×7 94.71%, no LKP 94.73%, 3×3 94.72%). Our next step was '
     'to compare LSNet with a strong CNN, under one tuned recipe, on a face dataset before adopting it for '
     'deepfake detection.')
para('*Why Option 3 rather than Option 1.* Option 1 asks us to implement a fix for the gap we found. Our gap is a '
     'null result: no clean-accuracy gain is left to recover, and training longer would test the paper’s claim, '
     'not ours. Large kernels are, however, argued to give larger effective receptive fields and more shape bias '
     '[4], which should matter most when local evidence is damaged. Robustness to such damage is a class topic '
     '(robustness and trustworthy AI) and the practical requirement stated above. We therefore keep the Option 1 '
     'comparators (A1 CNN, LSNet and its LKP ablation) and the critique’s next step, but ask a robustness question '
     'in the style of common-corruption benchmarks [5], on Fashion-MNIST and on FakeAVCeleb [6].')
para('**Research question.** *Does LSNet’s 7×7 LKP retain more test accuracy (Fashion-MNIST) or clip-level AUC '
     '(FakeAVCeleb face frames) under common corruptions than a 3×3 LKP, no LKP, and a tuned small CNN, when all '
     'four are trained by the same tuned recipe?*')
para('A pilot on validation data only gave four hypotheses, which we wrote into a protocol before training: '
     '(H1) 7×7 beats 3×3 under occlusion on Fashion-MNIST, more so for larger occluders; (H2) on clean images '
     'the three LSNet variants differ by under 0.5 pp (Fashion-MNIST) and 2 AUC points (FakeAVCeleb); (H3) LSNet '
     'loses more than the CNN under additive noise; (H4) on FakeAVCeleb, 7×7 beats 3×3 under block-wise '
     'occlusion (BW) and video compression (VC).')

heading('II. Method and Experimental Setup')
subheading('A. Models')
para('Our baseline is the A1 CNN (conv16–pool–conv32–pool–fc64), with 0.11 M parameters for 28×28 grayscale input '
     'and 1.61 M for 112×112 RGB input, which differ only in input channels, flatten size and output layer. The '
     'method under study is LSNet-T [2], built from the official code (commit cbe737c; widths 64/128/256/384, '
     'depths 0/2/8/10). To isolate the large kernel, two ablations change only the LKP depthwise convolution: '
     'the *3×3* variant shrinks it from 7×7, and the *no-LKP* variant removes it but keeps its BatchNorm. All three variants have 11.00–11.03 M parameters. Only the stem strides are '
     'adapted, so that the feature maps match LSNet-T at its native 224 px (28/14/7/4): strides of 1 for '
     'Fashion-MNIST, and 2, 2, 1 for FakeAVCeleb frames at 112 px. All runs used CPU nodes, with a pure-PyTorch '
     'version of the parameter-free aggregation operator that computes the same operation as the official Triton kernel.')
subheading('B. Datasets and Splits')
para('*Fashion-MNIST.* We reuse the audited A1 split (53,979 training and 5,998 validation images) and the '
     'official 10,000-image test set, grouped into 9,999 near-duplicate groups for resampling. *FakeAVCeleb.* From '
     'FakeAVCeleb v1.2 [6] we take real clips and visual fakes from the FakeVideo-RealAudio subset (Wav2Lip, FSGAN, '
     'FaceSwap). Identities are split disjointly into 250/50/200 training/validation/test identities, stratified '
     'over the ten race × gender cells. Each training identity contributes its real clip (64 frames) and two fakes by '
     'different methods (32 frames each), giving 31,968 class-balanced frames. Validation and test identities '
     'contribute one real and one fake clip of 16 frames each: 1,600 validation and 6,400 test frames, or 400 test clips (200 real; 69 Wav2Lip, 68 FaceSwap, 63 FSGAN). Frames are sampled uniformly and '
     'downsampled from 224 to 112 px.')
subheading('C. Training and Model Selection')
para('All models share one recipe: AdamW (weight decay 0.025) with linear warm-up and cosine decay, random '
     'cropping from zero padding (4 / 8 px) and horizontal flips, batch size 256 / 128, and 100 / 30 epochs '
     '(Fashion-MNIST / FakeAVCeleb), evaluating the final-epoch checkpoint. Each model’s learning rate was '
     'selected with seed 42 on clean validation data only (final-epoch accuracy, or clip AUC over the last five '
     'epochs), from {3e-4, 1e-3, 3e-3} for the CNN and {1e-3, 3e-3, 6e-3} for LSNet. Ties within 0.1 pp or 0.5 AUC points went to the smaller rate. A protocol amendment, fixed before any selection, extended a grid by 2× '
     'whenever its top value won. This happened three times, and each time the tie rule kept the original rate '
     '(Table I). Seeds 43–46 were then trained at each selected rate, and all 40 checkpoints were SHA-256 hashed and frozen before any test image was loaded.')
subheading('D. Corruptions, Metrics and Statistical Inference')
para('Corruptions are applied at test time only, with fixed seeds, so all models see identical inputs. '
     'Fashion-MNIST has 15 conditions: JPEG quality 90–10 (5 levels), a randomly placed black square of side '
     '4–16 px (4), Gaussian noise with σ = 0.1–0.3 (3) and Gaussian blur of radius 0.5–1.5 (3). FakeAVCeleb uses '
     'the 35 conditions of DeeperForensics-1.0 [1], applied at 224 px before downsampling, seven types × five levels: colour saturation (CS), colour contrast (CC), block-wise occlusion (BW, 16–80 grey '
     '8×8 px blocks), colour Gaussian noise (GNC), Gaussian blur (GB), pixelation (labelled JPEG in [1]) and H.264 '
     'compression (VC, CRF 30–40). Metrics are top-1 accuracy and clip-level AUC (clip score = mean frame probability '
     'of fake), each also averaged over all corrupted conditions, plus parameters, CPU training time and CPU '
     'latency at batch size 1. Contrasts are estimated with a paired '
     'bootstrap (2,000 resamples of test near-duplicate groups or identities) on seed-averaged scores. '
     '**An effect is claimed only if the 95% interval excludes 0 and at least 4 of 5 seeds agree in sign.** '
     'H1–H4 are confirmatory. All other contrasts are exploratory and uncorrected for multiplicity. The study used '
     '59 training runs and about 200 CPU-job hours on the UAEU HPC cluster (32 cores per LSNet job).')

# ---------------------------------------------------------------- full-width table + figure
new_section(1)
table_caption('Table I', 'Main comparison (mean ± SD over five seeds). Cost: parameters, mean CPU training '
              'hours, median CPU latency per image (batch 1; CNN 8 threads, LSNet 32).')
hdr = ['Model', 'Learning rate', 'Params (M)', 'Train (h)', 'CPU ms/img', 'Clean', 'Mean of corrupted', 'Drop']
rows = [
    ['Fashion-MNIST: test accuracy (%), 15 corrupted conditions'],
    ['A1 CNN', '3e-3', '0.106', '0.14', '0.16', '92.12 ± 0.23', '68.32 ± 0.97', '−23.8'],
    ['LSNet-T, 7×7 LKP', '3e-3', '11.03', '7.18', '16.8', '94.55 ± 0.16', '**71.71 ± 0.77**', '**−22.8**'],
    ['LSNet-T, 3×3 LKP', '6e-3', '11.01', '7.07', '16.5', '**94.89 ± 0.24**', '70.41 ± 0.96', '−24.5'],
    ['LSNet-T, no LKP', '6e-3', '11.00', '7.95', '15.6', '94.83 ± 0.18', '70.15 ± 0.92', '−24.7'],
    ['FakeAVCeleb frames: clip AUC (%), 35 corrupted conditions'],
    ['A1 CNN (lr at lower grid edge, Sec. IV)', '3e-4', '1.61', '0.26', '0.42', '82.95 ± 1.30', '72.53 ± 1.00', '−10.4'],
    ['LSNet-T, 7×7 LKP', '3e-3', '11.03', '1.46', '16.7', '87.16 ± 2.04', '73.94 ± 0.82', '−13.2'],
    ['LSNet-T, 3×3 LKP', '3e-3', '11.00', '1.43', '16.5', '87.45 ± 3.27', '73.78 ± 1.73', '−13.7'],
    ['LSNet-T, no LKP', '3e-3', '11.00', '1.40', '15.9', '**88.49 ± 2.43**', '**74.00 ± 0.90**', '−14.5'],
]
make_table(hdr, rows, [2.05, 0.75, 0.7, 0.6, 0.7, 0.9, 1.05, 0.5], group_rows=(0, 5), rule_rows=(4,))
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(6)
p.add_run().add_picture(str(FIG), width=Inches(7.16))
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
p.paragraph_format.space_after = Pt(6)
runs(p, 'Fig. 1. Robustness curves, mean over five seeds. (a) Fashion-MNIST accuracy against the side of the black '
     'square. (b) Fashion-MNIST accuracy against Gaussian noise. Error bars in (a) and (b) are ±1 SD over seeds. '
     '(c) FakeAVCeleb clip AUC per DeeperForensics corruption type, averaged over its five levels. JPEG* is the '
     'benchmark’s pixelation operator.', size=8)

# ---------------------------------------------------------------- two-column results
new_section(2)
heading('III. Results and Analysis')
subheading('A. LSNet Versus the CNN')
para('Table I and Fig. 1 give the main comparison. LSNet-T leads the CNN on clean data, by 2.4 pp on '
     'Fashion-MNIST and 4.2 AUC points on FakeAVCeleb, but its lead under corruption depends on what the '
     'corruption removes (Fig. 1(c)). On FakeAVCeleb, averaged over the five levels of each type, the 7×7 model '
     'leads under saturation, contrast and block-wise occlusion (84.1, 81.5 and 84.4 vs. 79.1, 75.9 and 80.4 AUC), '
     'ties under video compression (79.0 vs. 78.9) and trails under pixelation, blur and noise (69.8, 62.4 and 56.4 '
     'vs. 71.2, 64.3 and 57.9). The largest gap is at the mildest noise level (GNC1), where the 7×7 model is 10.8 '
     'AUC points behind on seed-averaged scores (95% CI [−13.9, −7.5]; 7.2 as a mean of per-seed gaps), with all '
     'five seeds agreeing (exploratory). Fashion-MNIST shows the same reversal: at σ = 0.2 the 7×7 model is 5.1 pp *below* the CNN '
     '(claimed, 5/5 seeds).')
para('We attribute this split to a property of the corruptions. Saturation, contrast and blocks preserve edges '
     'and texture, whereas pixelation, blur and noise remove fine detail. A plausible, untested explanation is that '
     'LSNet relies on fine texture, while the two-layer CNN with early pooling relies on coarser cues. A '
     'better-tuned FakeAVCeleb CNN (Sec. IV) would strengthen the reversal but narrow LSNet’s lead elsewhere. '
     'Moreover, LSNet has about '
     '100× the CNN’s parameters and latency on Fashion-MNIST, so this comparison confounds design with size. '
     'Because the LKP depthwise kernel accounts for only about 0.25% of LSNet’s parameters (about 1 ms of '
     'latency), the LKP ablation below is the size-controlled test.')

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(5)
p.paragraph_format.keep_with_next = True
p.add_run().add_picture(str(FIG2), width=Inches(3.5))
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
p.paragraph_format.space_after = Pt(5)
runs(p, 'Fig. 2. H1 on Fashion-MNIST. (a) Accuracy of the 7×7 model minus each comparator against the side of the '
     'black square, with paired 95% bootstrap intervals. Filled markers meet the claim rule (interval excludes 0 '
     'and at least 4 of 5 seeds share the sign). Hollow markers do not. (b) The 16-px contrast against 3×3 for '
     'each training seed. The band is the 95% interval over test images, [1.89, 2.74].', size=8)

subheading('B. Large-Kernel Ablation Under Occlusion (H1)')
para('H1 is partly supported. The 7×7 advantage over 3×3 grows with the side of the square (Fig. 2(a)): −0.44, '
     '+0.52, +1.87 and +2.31 pp at 4, 8, 12 and 16 px. It meets the claim rule only at 12 px, because at 16 px two '
     'of the five seeds reverse its sign (Fig. 2(b)). Against no LKP the advantage is claimed at both 12 and 16 px '
     '(+2.35 and +4.63 pp, exploratory).')
para('Fig. 3 illustrates the geometry on one test image. At 12 px, a 3×3 window centred on any of 16 cells sees '
     'only the square, whereas every 7×7 window reaches past it. At 16 px the counts are 35 and 5. A 4-px square '
     'spans only two cells, so any kernel bridges it. On this image every model is correct up to 12 px in at least '
     '4 of 5 seeds, and at 16 px the 7×7 model in 4 seeds against 2 for the 3×3 and no-LKP models. A single image illustrates the mechanism but does not test it.')
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(5)
p.paragraph_format.keep_with_next = True
p.add_run().add_picture(str(FIG3), width=Inches(3.5))
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
p.paragraph_format.space_after = Pt(5)
runs(p, 'Fig. 3. Where the square is and what each kernel sees. Fashion-MNIST test image 1264 (a bag) with the '
     'squares used in the study (dashed outline). The grid is the 14×14 feature map on which the first LKP runs. '
     'In an orange (blind) cell a 3×3 window contains only the square. In a blue cell a 7×7 window does too. Cells '
     'are nominal 2×2-px areas, because earlier layers already mix neighbouring pixels. A cell is covered only if '
     'all four of its pixels are black, and windows are clipped at the image border. The 16-px square starts on an '
     'odd row, so it fully covers only seven cell rows and a 7×7 window fits inside it along one row. The rows give the '
     'blind-cell counts, the seeds (of 5) that classify this image correctly, and the Fig. 2(a) contrast against '
     '3×3 over all test images (bold: claim rule met). The image was chosen by geometry before any prediction was '
     'inspected.', size=8)

subheading('C. Clean Accuracy, Noise and Transfer (H2–H4)')
para('H2 is supported on Fashion-MNIST (Fig. 4). The three variants differ by less than 0.5 pp, although 7×7 is '
     'consistently 0.3 pp *worse* (5/5 seeds), echoing the clean-accuracy null result of A2. On FakeAVCeleb the '
     'point estimates lie within 2 AUC points, but the 7×7 − no LKP interval reaches −2.65, so equivalence is not '
     'established there.')
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(5)
p.paragraph_format.keep_with_next = True
p.add_run().add_picture(str(FIG4), width=Inches(3.5))
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
p.paragraph_format.space_after = Pt(5)
runs(p, 'Fig. 4. H2 to H4 and the mean over all corrupted conditions: 7×7 minus comparator with paired 95% bootstrap '
     'intervals, in pp for Fashion-MNIST (FMNIST) and AUC points for FakeAVCeleb (FAV). Marker shape and colour '
     'name the comparator as in Fig. 1 (triangle 3×3, diamond no LKP, square CNN). Filled markers and bold values '
     'meet the claim rule. Δ is the difference, and Seeds counts the seeds sharing its sign. FAV differences are '
     'AUCs of seed-averaged clip scores (Sec. II-D), so they can differ slightly from differences of the Table I '
     'means.', size=8)

para('H3 is supported at mild noise. From clean images to σ = 0.1, the CNN loses 28.7 pp and the LSNet variants '
     '35.3–39.9 pp. On FakeAVCeleb at GNC level 1, the drops are 15.4 and 26.8 AUC points for the CNN and the 7×7 '
     'model. The pre-specified contrasts on absolute scores, stricter because LSNet starts higher, meet the claim '
     'rule at σ = 0.2. At the strongest noise every model is near chance.')
para('H4 is not supported. Under block-wise occlusion the 7×7 − 3×3 estimate rises with level (−0.18 to +1.22) but '
     'never meets the rule. Each BW block covers 8 of 224 px, a small occluder that any kernel bridges, as in the '
     '4-px case. Under video compression the sign reverses: 7×7 is never better than 3×3, and against no LKP it is '
     'significantly worse at level 3 (−1.64, 4/5 seeds, exploratory). Among the exploratory contrasts, 7×7 leads '
     '3×3 under strong colour saturation (up to +3.8 AUC at level 5) but trails it under pixelation (−3.1 at level '
     '2), and averaged over all 35 conditions the three variants tie (73.8–74.0 AUC).')
subheading('D. Seed Variability')
para('Differences between training seeds are often larger than differences between architectures. At 16-px '
     'occlusion the test-image interval for 7×7 − 3×3 is narrow, [1.89, 2.74], yet the five seeds range from −5.0 '
     'to +11.0 pp (Fig. 2(b)), so we do not claim the effect. Such intervals resample test images, not training '
     'runs. The 4-of-5 rule rejected 20 of the 56 Fashion-MNIST contrasts whose intervals excluded 0. A '
     'single-seed robustness ablation, as reported for clean accuracy in the LSNet paper, would therefore have '
     'produced confident but unreproducible claims.')
para('In summary, the answer to our research question is largely negative. The 7×7 LKP improves robustness only '
     'to large occluders on small grayscale images, by about 2 pp, and the gain does not transfer to deepfake face '
     'frames. LSNet’s advantage over the CNN reflects its size rather than the large kernel, and corruptions that '
     'remove fine detail reverse it. With A1 and A2, this suggests that a wider view adds no clean accuracy once '
     'training is strong, and helps only when an occluder exceeds what a 3×3 window can bridge.')

heading('IV. Limitations and Future Work')
para('Our conclusions are subject to four limitations. First, the FakeAVCeleb CNN selected the smallest learning '
     'rate in its grid, which we did not extend, so it may be under-tuned and its gap to LSNet overstated. Second, '
     'the CNN and LSNet differ greatly in capacity (0.1–1.6 M vs. 11 M parameters), so comparing them confounds '
     'architecture with size. Our claims about the large kernel therefore rest on the capacity-controlled LKP '
     'ablation. Third, the Fashion-MNIST test set was already used in A1 and A2, though never under corruption, and '
     'the FakeAVCeleb evaluation is narrow: visual frames only, at 112 px, with 200 test identities and three '
     'manipulation methods. Fourth, the bootstrap intervals reflect test sampling only, and training variability '
     'enters solely through five seeds. A longer study would add a capacity-matched CNN, test larger kernels [4] '
     'to see whether the occlusion benefit grows or saturates, include corruption-aware training, and use '
     'frequency filtering to test directly our explanation that LSNet relies on fine texture.')

heading('V. Reproducibility, AI Use and Contributions')
para('*Reproducibility.* The protocol (written before training), validation-only selection, checkpoint and '
     'source hashes, Slurm pipeline and analysis code are provided in [repository link / zip]. Every number in '
     'this report is recomputed from saved test scores by analyze.py, and Figs. 1 to 4 are drawn from the same outputs by report_figures_ieee.py. Three deviations from the protocol are logged with the code: a typo giving 17 rather than 15 Fashion-MNIST conditions; initial scoring jobs that failed before loading any data and were re-run; and a first analysis that computed FakeAVCeleb intervals for only 15 key conditions, completed later with the same code and resampling seed. *AI use.* An AI assistant (Claude) helped '
     'write and debug the code, run and monitor the HPC pipeline, compute the analysis, and draft the text and '
     'figures. [Members: state how you checked the results and the text.] *Contributions.* [Member 1] was responsible '
     'for the research question and study design: the validation-only pilot that produced H1–H4, the protocol, the '
     'training recipe and learning-rate selection, the 59 training runs and the checkpoint freeze. They presented '
     'the motivation, the LSNet overview, the critique verdict and the research question, and assembled this '
     'report. [Member 2] was responsible for the data and the main comparison: the identity-disjoint FakeAVCeleb '
     'split, the test-time corruptions, scoring of the frozen runs, Table I and Fig. 1. They presented the '
     'reality check of the critique and the LSNet-versus-CNN results, and prepared the slides. [Member 3] was '
     'responsible for the statistical analysis: the paired bootstrap and seed rule, the LKP ablation and '
     'seed-variance results, Figs. 2–4, the limitations and the verification script. They presented how the '
     'authors tested LSNet, the weakest point of their evidence, the ablation, the seed analysis and the answer.', indent=False)

heading('References')
refs = [
    '[1] L. Jiang, R. Li, W. Wu, C. Qian, C. C. Loy, “DeeperForensics-1.0: A large-scale dataset for real-world '
    'face forgery detection,” in *Proc. CVPR*, 2020.',
    '[2] A. Wang, H. Chen, Z. Lin, J. Han, G. Ding, “LSNet: See large, focus small,” in *Proc. CVPR*, 2025.',
    '[3] H. Xiao, K. Rasul, R. Vollgraf, “Fashion-MNIST: A novel image dataset for benchmarking machine learning '
    'algorithms,” arXiv:1708.07747, 2017.',
    '[4] X. Ding, X. Zhang, J. Han, G. Ding, “Scaling up your kernels to 31×31: Revisiting large kernel design in '
    'CNNs,” in *Proc. CVPR*, 2022.',
    '[5] D. Hendrycks, T. Dietterich, “Benchmarking neural network robustness to common corruptions and '
    'perturbations,” in *Proc. ICLR*, 2019.',
    '[6] H. Khalid, S. Tariq, M. Kim, S. S. Woo, “FakeAVCeleb: A novel audio-video multimodal deepfake dataset,” '
    'in *NeurIPS Datasets and Benchmarks*, 2021.',
]
for r in refs:
    para(r, indent=False, size=8)

doc.core_properties.title = 'CSBP711 Course Project Report'
doc.core_properties.author = 'CSBP711 group'
doc.core_properties.last_modified_by = 'CSBP711 group'
doc.save(OUT)
print('wrote', OUT)
