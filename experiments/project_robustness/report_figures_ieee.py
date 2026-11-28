"""Figures 1 to 4 of the course-project report, in IEEE figure style, drawn only from the frozen study's outputs.

Usage: python -I report_figures_ieee.py REPORTS_DIR TEST_NPZ FMNIST_SCORES_DIR OUT_DIR
  REPORTS_DIR        reports/ with fmnist_summary.csv, fav_summary.csv, fmnist_contrasts.csv, fav_contrasts.csv
  TEST_NPZ           audited Fashion-MNIST test set (hash-checked against the protocol)
  FMNIST_SCORES_DIR  test_scores/fmnist/<model>_s<seed>.npz (per-image class probabilities)
Writes report_fig1.png ... report_fig4.png (600 dpi) and report_figs.json (every plotted value).

IEEE rules followed: final size 3.5 in (one column) or 7.16 in (two columns), Times New Roman, all text 8 pt at final
size, no titles inside the figure, panel labels (a), (b) centred under each panel, axis labels with units in parentheses,
600 dpi, and every series told apart by marker shape or hatch as well as colour, so it survives greyscale printing.
"""
import csv, hashlib, json, sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

REP, TEST, SCORES, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
PT, DPI = 8, 600
INK, MUTED, GRID = '#000000', '#444444', '#d0d0d0'
MODELS = ['cnn', 'full', 'small_lkp', 'no_lkp']
LABEL = {'cnn': 'A1 CNN', 'full': 'LSNet 7×7', 'small_lkp': 'LSNet 3×3', 'no_lkp': 'LSNet no LKP'}
VS = {'cnn': 'vs CNN', 'small_lkp': 'vs 3×3', 'no_lkp': 'vs no LKP'}
COLOR = {'cnn': '#6b6b68', 'full': '#2a78d6', 'small_lkp': '#eb6834', 'no_lkp': '#1baf7a'}
MARK = {'cnn': 's', 'full': 'o', 'small_lkp': '^', 'no_lkp': 'D'}
HATCH = {'cnn': '', 'full': '////', 'small_lkp': '....', 'no_lkp': 'xxxx'}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'], 'font.size': PT, 'axes.titlesize': PT,
                     'axes.labelsize': PT, 'xtick.labelsize': PT, 'ytick.labelsize': PT, 'legend.fontsize': PT,
                     'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'hatch.linewidth': 0.5, 'mathtext.fontset': 'stix'})
DATA = {}


def signed(v, nd=2):
    return f'{v:+.{nd}f}'.replace('-', '−')


def summary(name, key):
    return {(r['model'], r['condition']): (float(r[key + '_mean']), float(r[key + '_sd'])) for r in csv.DictReader(open(REP / name))}


def contrasts(name, key):
    out = {}
    for r in csv.DictReader(open(REP / name)):
        if r['ci_lo'] in ('nan', ''):
            continue
        out[(r['contrast'], r['condition'])] = dict(d=float(r[key]), lo=float(r['ci_lo']), hi=float(r['ci_hi']),
                                                     seeds=json.loads(r['per_seed']), same=int(r['seeds_same_sign']),
                                                     claim=r['claim'] == 'True')
    return out


def panel_label(fig, ax, text, y):
    box = ax.get_position()
    fig.text((box.x0 + box.x1) / 2, y, text, ha='center', va='bottom', color=INK, fontsize=PT)


def save(fig, n):
    fig.savefig(OUT / f'report_fig{n}.png', dpi=DPI)
    plt.close(fig)


FMS, FVS = summary('fmnist_summary.csv', 'acc'), summary('fav_summary.csv', 'auc')
FM, FV = contrasts('fmnist_contrasts.csv', 'diff_pp'), contrasts('fav_contrasts.csv', 'diff_auc')

# ================================================================== Fig. 1 (two columns): robustness curves
fig = plt.figure(figsize=(7.16, 2.4))
axes = [fig.add_axes(b) for b in ([0.062, 0.27, 0.215, 0.585], [0.348, 0.27, 0.215, 0.585], [0.635, 0.27, 0.36, 0.585])]
d1 = {}
for ax, key, conds, xs, xl in ((axes[0], 'a', ['clean', 'occ4', 'occ8', 'occ12', 'occ16'], [0, 4, 8, 12, 16], 'Square side (px)'),
                               (axes[1], 'b', ['clean', 'noise0.1', 'noise0.2', 'noise0.3'], [0, .1, .2, .3], 'Noise σ')):
    d1[key] = {'x': xs, 'conditions': conds, 'series': {}}
    for m in MODELS:
        mu = [FMS[(m, c)][0] for c in conds]; sd = [FMS[(m, c)][1] for c in conds]
        ax.errorbar(xs, mu, yerr=sd, color=COLOR[m], marker=MARK[m], ms=3.6, lw=1.1, capsize=1.6, elinewidth=0.7, mew=0.7)
        d1[key]['series'][m] = {'mean': mu, 'sd': sd}
    ax.set_xticks(xs, [str(v) for v in xs]); ax.set_xlabel(xl, labelpad=1.5)
    ax.set_ylabel('Test accuracy (%)', labelpad=2)
    ax.grid(axis='y', color=GRID, lw=0.4); ax.set_axisbelow(True)
types = ['CS', 'CC', 'BW', 'VC', 'JPEG', 'GB', 'GNC']
x = np.arange(len(types)); w = 0.2
d1['c'] = {'types': types, 'series': {}}
for i, m in enumerate(MODELS):
    mu = [float(np.mean([FVS[(m, f'{t}{k}')][0] for k in range(1, 6)])) for t in types]
    axes[2].bar(x + (i - 1.5) * w, mu, w * 0.9, color=COLOR[m], hatch=HATCH[m], edgecolor='white', linewidth=0)
    d1['c']['series'][m] = mu
axes[2].set_xticks(x, ['CS', 'CC', 'BW', 'VC', 'JPEG*', 'GB', 'GNC'])
axes[2].set_ylim(50, 92); axes[2].set_yticks([50, 60, 70, 80, 90])
axes[2].set_ylabel('Clip AUC (%)', labelpad=2); axes[2].set_xlabel('Corruption type', labelpad=1.5)
axes[2].grid(axis='y', color=GRID, lw=0.4); axes[2].set_axisbelow(True)
for xv in (2.5, 3.5):
    axes[2].axvline(xv, color=MUTED, lw=0.6, ls=':')
for xv, t in ((1, 'Edges kept'), (3, 'Codec'), (5, 'Fine detail removed')):
    axes[2].text(xv, 91.6, t, ha='center', va='top', color=INK, fontsize=PT)
handles = [(Line2D([], [], color=COLOR[m], marker=MARK[m], ms=3.6, lw=1.1, mew=0.7),
            Patch(facecolor=COLOR[m], hatch=HATCH[m], edgecolor='white', linewidth=0)) for m in MODELS]
from matplotlib.legend_handler import HandlerTuple
fig.legend(handles, [LABEL[m] for m in MODELS], loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.012),
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)}, handlelength=3.4, columnspacing=1.8, handletextpad=0.5)
for ax, t in zip(axes, '(a) (b) (c)'.split()):
    panel_label(fig, ax, t, 0.012)
DATA['fig1'] = d1
save(fig, 1)

# ================================================================== Fig. 2 (one column): H1 and the 16 px seeds
CLAIM_HANDLES = [Line2D([], [], color=INK, marker='o', ms=4, lw=0, mfc=INK, mew=0.8),
                 Line2D([], [], color=INK, marker='o', ms=4, lw=0, mfc='white', mew=0.8)]
fig = plt.figure(figsize=(3.5, 2.0))
a = fig.add_axes([0.125, 0.335, 0.385, 0.48]); b = fig.add_axes([0.675, 0.335, 0.315, 0.48])
conds, xs = ['clean', 'occ4', 'occ8', 'occ12', 'occ16'], [0, 1, 2, 3, 4]
a.axhline(0, color=INK, lw=0.6)
d2a = {'conditions': conds, 'x_labels': ['Clean', '4', '8', '12', '16'], 'series': {}}
for comp, dx in (('small_lkp', -0.07), ('no_lkp', 0.07)):
    rows = [FM[(f'full-{comp}', c)] for c in conds]
    xx = np.array(xs) + dx
    a.plot(xx, [r['d'] for r in rows], color=COLOR[comp], lw=1.1, zorder=2)
    a.errorbar(xx, [r['d'] for r in rows], yerr=[[r['d'] - r['lo'] for r in rows], [r['hi'] - r['d'] for r in rows]],
               fmt='none', ecolor=COLOR[comp], elinewidth=0.7, capsize=1.5, zorder=2)
    for xv, r in zip(xx, rows):
        a.plot(xv, r['d'], MARK[comp], ms=4.4, mec=COLOR[comp], mew=0.9, mfc=COLOR[comp] if r['claim'] else 'white', zorder=3)
    d2a['series'][comp] = {k: [r[k] for r in rows] for k in ('d', 'lo', 'hi', 'same', 'claim')}
a.set_xlim(-0.35, 4.35); a.set_ylim(-1.3, 5.6); a.set_yticks([0, 2, 4])
a.set_xticks(xs, d2a['x_labels']); a.set_xlabel('Square side (px)', labelpad=1.5)
a.set_ylabel('7×7 minus comparator (pp)', labelpad=2, y=0.44)
a.grid(axis='y', color=GRID, lw=0.4); a.set_axisbelow(True)
r16 = FM[('full-small_lkp', 'occ16')]
b.axhspan(r16['lo'], r16['hi'], color=COLOR['small_lkp'], alpha=0.3, lw=0)
b.axhline(0, color=INK, lw=0.6)
b.bar(range(5), r16['seeds'], 0.62, color=COLOR['small_lkp'], zorder=3)
kmax, kmin = int(np.argmax(r16['seeds'])), int(np.argmin(r16['seeds']))
b.text(kmax + 0.42, r16['seeds'][kmax], signed(r16['seeds'][kmax], 1), ha='left', va='center', color=INK, fontsize=PT)
b.text(kmin - 0.42, r16['seeds'][kmin], signed(r16['seeds'][kmin], 1), ha='right', va='center', color=INK, fontsize=PT)
b.set_xticks(range(5), ['42', '43', '44', '45', '46']); b.set_xlabel('Training seed', labelpad=1.5)
b.set_ylim(-7.5, 13.5); b.set_yticks([-5, 0, 5, 10], ['−5', '0', '5', '10'])
b.set_ylabel('7×7 − 3×3 at 16 px (pp)', labelpad=1, y=0.44)
b.grid(axis='y', color=GRID, lw=0.4); b.set_axisbelow(True)
fig.legend([Line2D([], [], color=COLOR['small_lkp'], marker='^', ms=4.4, lw=1.1, mew=0.9),
            Line2D([], [], color=COLOR['no_lkp'], marker='D', ms=4.4, lw=1.1, mew=0.9)] + CLAIM_HANDLES,
           ['vs 3×3', 'vs no LKP', 'Claim rule met', 'Not met'], loc='upper center', ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.02), handlelength=1.5, columnspacing=1.0, handletextpad=0.35)
panel_label(fig, a, '(a)', 0.012); panel_label(fig, b, '(b)', 0.012)
DATA['fig2'] = {'a': d2a, 'b': {'seed_ids': [42, 43, 44, 45, 46], 'seeds': r16['seeds'], 'ci': [r16['lo'], r16['hi']], 'mean': r16['d']}}
save(fig, 2)

# ================================================================== Fig. 3 (one column): occlusion example
TEST_SHA = '1d11fe7236c4185fd1548a76f6bf8c102c3f310bc437ab4ef3243b5f6d17ac04'   # project_robustness/protocol.json
assert hashlib.sha256(open(TEST, 'rb').read()).hexdigest() == TEST_SHA, 'not the audited test set'
z = np.load(TEST, allow_pickle=False)
X, Y = z['x_test'].reshape(-1, 28, 28), z['y_test']
IDX = 1264   # chosen by geometry only, before predictions were inspected
CLASSES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


def square(size):
    """Same draws as project_robustness/common.py occlude()."""
    rng = np.random.default_rng(711 + size)
    r, c_ = rng.integers(0, 28 - size + 1, len(X)), rng.integers(0, 28 - size + 1, len(X))
    return int(r[IDX]), int(c_[IDX])


def blind_cells(r, c_, size, k):
    """Cells of the 14×14 map (nominal 2×2 px each) whose k×k window contains only fully covered cells."""
    covered = np.array([[r <= 2 * i and 2 * i + 1 < r + size and c_ <= 2 * j and 2 * j + 1 < c_ + size for j in range(14)] for i in range(14)])
    h = k // 2
    return np.array([[covered[max(i - h, 0):i + h + 1, max(j - h, 0):j + h + 1].all() for j in range(14)] for i in range(14)])


def seeds_correct(model, cond):
    return int(sum(np.load(SCORES / f'{model}_s{s}.npz')[cond][IDX].argmax() == Y[IDX] for s in range(42, 47)))


fig = plt.figure(figsize=(3.5, 1.98))
d3 = {'test_index': IDX, 'class': CLASSES[int(Y[IDX])], 'panels': {}}
PW, X0, GAP, TOP, AR = 0.168, 0.305, 0.008, 0.80, 3.5 / 1.98
ROW0, ROWH = 0.415, 0.088
for n, size in enumerate((4, 8, 12, 16)):
    r, c_ = square(size)
    img = X[IDX].copy(); img[r:r + size, c_:c_ + size] = 0
    ax = fig.add_axes([X0 + n * (PW + GAP), TOP - PW * AR, PW, PW * AR])
    ax.imshow(img, cmap='gray', vmin=0, vmax=255, extent=(0, 28, 28, 0), interpolation='nearest')
    for g in range(0, 29, 2):
        ax.plot([g, g], [0, 28], color='#8a8a8a', lw=0.2); ax.plot([0, 28], [g, g], color='#8a8a8a', lw=0.2)
    b3, b7 = blind_cells(r, c_, size, 3), blind_cells(r, c_, size, 7)
    for i in range(14):
        for j in range(14):
            if b3[i, j]:
                ax.add_patch(Rectangle((2 * j + 0.2, 2 * i + 0.2), 1.6, 1.6, fc=COLOR['small_lkp'], ec='none'))
            if b7[i, j]:
                ax.add_patch(Rectangle((2 * j + 0.2, 2 * i + 0.2), 1.6, 1.6, fc=COLOR['full'], ec='white', lw=0.5))
    ax.add_patch(Rectangle((c_, r), size, size, fc='none', ec='white', lw=0.7, ls=(0, (2, 1.5))))
    ax.set_xlim(0, 28); ax.set_ylim(28, 0); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(INK); s.set_linewidth(0.5)
    ax.set_title(f'{size} px', color=INK, fontsize=PT, pad=2)
    d = FM[('full-small_lkp', f'occ{size}')]
    p = {'square_row_col': [r, c_], 'blind_3x3': int(b3.sum()), 'blind_7x7': int(b7.sum()),
         'blind_3x3_cells': [[int(i), int(j)] for i, j in zip(*np.where(b3))],
         'blind_7x7_cells': [[int(i), int(j)] for i, j in zip(*np.where(b7))],
         'correct': {m: seeds_correct(m, f'occ{size}') for m in MODELS}, 'gain_vs_3x3': d['d'], 'claim': d['claim']}
    d3['panels'][str(size)] = p
    xc = X0 + n * (PW + GAP) + PW / 2
    for k, t in enumerate([str(p['blind_3x3']), str(p['blind_7x7']), f"{p['correct']['full']}/5", f"{p['correct']['small_lkp']}/5",
                           signed(d['d'])]):
        fig.text(xc, ROW0 - k * ROWH, t, ha='center', va='center', color=INK, fontsize=PT,
                 fontweight='bold' if (k == 4 and d['claim']) else 'normal')
d3['row_labels'] = ['Blind cells, 3×3', 'Blind cells, 7×7', 'This image, 7×7', 'This image, 3×3', 'All images, Δ (pp)']
for k, t in enumerate(d3['row_labels']):
    fig.text(0.005, ROW0 - k * ROWH, t, ha='left', va='center', color=INK, fontsize=PT)
fig.text(X0 - 0.012, TOP - PW * AR / 2, 'Square side', ha='right', va='center', color=INK, fontsize=PT)
fig.legend([Patch(facecolor=COLOR['small_lkp']), Patch(facecolor=COLOR['full'])],
           ['3×3 window sees only the square', '7×7 window too'], loc='upper center', ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 1.02), handlelength=0.9, handleheight=0.8, columnspacing=1.4, handletextpad=0.45)
DATA['fig3'] = d3
save(fig, 3)

# ================================================================== Fig. 4 (one column): H2 to H4 and the summary
GROUPS = [
    ('H2\nClean', [('FMNIST, 3×3', 'FM', 'small_lkp', 'clean'), ('FMNIST, no LKP', 'FM', 'no_lkp', 'clean'),
                   ('FAV, 3×3', 'FV', 'small_lkp', 'clean'), ('FAV, no LKP', 'FV', 'no_lkp', 'clean')]),
    ('H3\nNoise,\nvs CNN', [('FMNIST σ = 0.1', 'FM', 'cnn', 'noise0.1'), ('FMNIST σ = 0.2', 'FM', 'cnn', 'noise0.2'),
                            ('FAV level 3', 'FV', 'cnn', 'GNC3')]),
    ('H4\nFAV,\nvs 3×3', [('Blocks level 1', 'FV', 'small_lkp', 'BW1'), ('Blocks level 3', 'FV', 'small_lkp', 'BW3'),
                          ('Blocks level 5', 'FV', 'small_lkp', 'BW5'), ('Codec level 1', 'FV', 'small_lkp', 'VC1'),
                          ('Codec level 3', 'FV', 'small_lkp', 'VC3'), ('Codec level 5', 'FV', 'small_lkp', 'VC5')]),
    ('Mean\nof all', [('FMNIST, 3×3', 'FM', 'small_lkp', 'mean_corrupted'), ('FMNIST, no LKP', 'FM', 'no_lkp', 'mean_corrupted'),
                      ('FAV, 3×3', 'FV', 'small_lkp', 'mean_corrupted'), ('FAV, no LKP', 'FV', 'no_lkp', 'mean_corrupted')]),
]
TABLES = {'FM': FM, 'FV': FV}
fig = plt.figure(figsize=(3.5, 2.9))
c = fig.add_axes([0.425, 0.128, 0.365, 0.74])
tr = c.get_yaxis_transform()
XG, XL, XD, XS = -1.155, -0.80, 1.335, 1.565     # group, label, delta, seeds columns (axes fraction)
y = 0.0
c.axvline(0, color=INK, lw=0.6, zorder=1)
d4 = {'x_range': [-6.0, 5.0], 'groups': []}
for gi, (title, rows) in enumerate(GROUPS):
    c.text(XG, y - 0.42, title, transform=tr, ha='left', va='top', color=INK, fontsize=PT, fontweight='bold', clip_on=False, linespacing=0.98)
    if gi:
        c.plot([XG, XS], [y - 0.7, y - 0.7], transform=tr, color=GRID, lw=0.5, clip_on=False)
    g = {'title': title.replace('\n', ' '), 'rows': []}
    for label, tab, comp, cond in rows:
        r = TABLES[tab][(f'full-{comp}', cond)]
        c.plot([r['lo'], r['hi']], [y, y], color=COLOR[comp], lw=1.0, solid_capstyle='butt', zorder=2)
        c.plot(r['d'], y, MARK[comp], ms=4.2, mec=COLOR[comp], mew=0.9, mfc=COLOR[comp] if r['claim'] else 'white', zorder=3)
        wgt = 'bold' if r['claim'] else 'normal'
        c.text(XL, y, label, transform=tr, ha='left', va='center', color=INK, fontsize=PT, clip_on=False)
        c.text(XD, y, signed(r['d']), transform=tr, ha='right', va='center', color=INK, fontsize=PT, clip_on=False, fontweight=wgt)
        c.text(XS, y, f"{r['same']}/5", transform=tr, ha='right', va='center', color=INK, fontsize=PT, clip_on=False, fontweight=wgt)
        g['rows'].append({'label': label, 'comparator': comp, 'condition': cond, 'dataset': tab, 'y': y,
                          'd': r['d'], 'lo': r['lo'], 'hi': r['hi'], 'same': r['same'], 'claim': r['claim']})
        y += 1
    y += 0.4
    d4['groups'].append(g)
c.text(XD - 0.06, -1.05, 'Δ', transform=tr, ha='right', va='center', color=INK, fontsize=PT, clip_on=False)
c.text(XS, -1.05, 'Seeds', transform=tr, ha='right', va='center', color=INK, fontsize=PT, clip_on=False)
d4['y_range'] = [y - 0.9, -0.62]
c.set_ylim(*d4['y_range']); c.set_xlim(*d4['x_range'])
c.set_yticks([]); c.spines['left'].set_visible(False)
c.set_xticks([-6, -4, -2, 0, 2, 4], ['−6', '−4', '−2', '0', '2', '4'])
c.set_xlabel('7×7 minus comparator (pp or AUC points)', labelpad=2)
c.grid(axis='x', color=GRID, lw=0.4); c.set_axisbelow(True)
fig.legend(CLAIM_HANDLES, ['Claim rule met', 'Not met'], loc='upper center', ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 1.012), handlelength=1.2, columnspacing=1.4, handletextpad=0.35)
DATA['fig4'] = d4
save(fig, 4)

json.dump(DATA, open(OUT / 'report_figs.json', 'w'), indent=1, ensure_ascii=False)
print('wrote report_fig1.png to report_fig4.png (600 dpi) and report_figs.json')
