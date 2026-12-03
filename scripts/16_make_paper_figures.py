"""Paper 2 figures from the Kaggle outputs (Steps 6, 9, 11, 12 and Cells 2, 3, 3b). Numbers copied from the printed results."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.linewidth': 0.8,
                     'axes.edgecolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333',
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'pdf.fonttype': 42})
INK, INK2, GRID = '#191919', '#555555', '#dddddd'
COL = {'T': '#f47230', 'G': '#00b894', 'Q': '#257de0'}          # validated slots (orange, aqua, blue)
MRK = {'T': 's', 'G': '^', 'Q': 'o'}                              # secondary encoding: shape
NAME = {'T': 'Plain classical twin (n=5)', 'G': 'Gain-matched classical twin (n=3)', 'Q': 'Quantum circuit (n=3)'}
SHORT = {'T': 'Plain\ntwin', 'G': 'Gain-matched\ntwin', 'Q': 'Quantum\ncircuit'}

# ---------------- data (E500, eps = 8/255, worst of BCE/margin) ----------------
drop_all = {'Q-orig': .0609, 'Q201': .1248, 'Q202': .1533, 'T101': .2450, 'T102': .2058, 'T103': .1739, 'T104': .2346, 'T105': .2018,
            'G301': .1265, 'G302': .1276, 'G303': .1384}
drop_six = {'Q-orig': .0833, 'Q201': .1515, 'Q202': .1728, 'T101': .2623, 'T102': .1986, 'T103': .1776, 'T104': .2294, 'T105': .1905,
            'G301': .1510, 'G302': .1403, 'G303': .1338}
clean = {'Q-orig': .7886, 'Q201': .8181, 'Q202': .8062, 'T101': .8068, 'T102': .8027, 'T103': .8098, 'T104': .8243, 'T105': .8081,
         'G301': .7875, 'G302': .7934, 'G303': .8082}
# Cell 3b (96 real validation lesions)
c3b = {  # core_out_std, branch_J_fro, eps8*L1
    'Q-orig': (.0231, 29.18, .112), 'Q201': (.0233, 22.62, .314), 'Q202': (.0309, 21.39, .324),
    'T101': (.2753, 10.68, .428), 'T102': (.2545, 12.56, .307), 'T103': (.2570, 10.46, .184), 'T104': (.2196, 13.28, .390), 'T105': (.2042, 12.33, .279)}
g_core_spread = {'G301': .0484, 'G302': .0528, 'G303': .0489}     # Step 11 check on 96 val lesions
grp = lambda k: k[0]
ORDER = ['T', 'G', 'Q']

def save(fig, name):
    fig.savefig(f'{name}.pdf', bbox_inches='tight'); fig.savefig(f'{name}.png', bbox_inches='tight'); plt.close(fig)

def strip(ax, data, ylabel, title, label_ids=('Q-orig',), fmt='{:.3f}'):
    rng = np.random.default_rng(3)
    for xi, g in enumerate(ORDER):
        ks = [k for k in data if grp(k) == g]; v = np.array([data[k] for k in ks])
        x = xi + rng.uniform(-0.13, 0.13, len(v))
        ax.scatter(x, v, s=34, marker=MRK[g], facecolor=COL[g], edgecolor=INK, linewidth=0.7, zorder=3)
        m = v.mean(); ax.hlines(m, xi-0.3, xi+0.3, color=INK, lw=1.6, zorder=4)
        for k, xx, vv in zip(ks, x, v):
            if k in label_ids: ax.annotate(k, (xx, vv), xytext=(-6, -2), textcoords='offset points', ha='right', va='center', fontsize=7, color=INK2)
    means = [np.mean([data[k] for k in data if grp(k) == g]) for g in ORDER]
    ax.set_xticks(range(3)); ax.set_xticklabels([f'{SHORT[g]}\nmean {fmt.format(mm)}' for g, mm in zip(ORDER, means)]); ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel(ylabel); ax.set_title(title, loc='left', color=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

# ---------------- Figure A: the decisive control ----------------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
strip(axs[0], drop_all, 'AUROC drop under attack (clean − adversarial)', '(a) All 11 classes')
strip(axs[1], drop_six, '', '(b) Six well-populated classes')
axs[0].set_ylim(0, 0.345)
for ax, (gt, gq) in zip(axs, ((-.0814, -.0178), (-.0700, -.0059))):
    pass
axs[0].text(1.0, 0.338, 'G vs T: −0.081 [−0.102, −0.062], p = 1/56\nQ vs G: −0.018 [−0.035, −0.003], p = 0.35', fontsize=6.8, color=INK2, va='top', ha='center')
axs[1].text(1.0, 0.338, 'G vs T: −0.070 [−0.079, −0.059], p = 1/56\nQ vs G: −0.006 [−0.017, +0.006], p = 0.50', fontsize=6.8, color=INK2, va='top', ha='center')
fig.tight_layout(w_pad=1.5); save(fig, 'Fig_A_gain_matched_control')

# ---------------- Figure B: where the low gain goes (Cell 3b + Step 11) ----------------
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw={'width_ratios': [1.35, 1, 1]})
spread = {k: v[0] for k, v in c3b.items()}; spread.update(g_core_spread)
panels = [(spread, 'Std of core output across lesions', '(a) Core output spread', '{:.3f}', ORDER),
          ({k: v[1] for k, v in c3b.items()}, '‖∂h/∂q‖$_F$ (core + q2c + LayerNorm)', '(b) Sensitivity after the core', '{:.1f}', ['T', 'Q']),
          ({k: v[2] for k, v in c3b.items()}, 'ε · ‖∇$_x$ BCE‖$_1$, ε = 8/255', '(c) Input-gradient size', '{:.2f}', ['T', 'Q'])]
rng = np.random.default_rng(5)
for ax, (d, yl, ti, fmt, order) in zip(axs, panels):
    for xi, g in enumerate(order):
        ks = [k for k in d if grp(k) == g]; v = np.array([d[k] for k in ks]); x = xi + rng.uniform(-0.12, 0.12, len(v))
        ax.scatter(x, v, s=30, marker=MRK[g], facecolor=COL[g], edgecolor=INK, linewidth=0.7, zorder=3)
        ax.hlines(v.mean(), xi-0.28, xi+0.28, color=INK, lw=1.5, zorder=4)
        for k, xx, vv in zip(ks, x, v):
            if k == 'Q-orig' and ti.startswith('(c)'): ax.annotate(k, (xx, vv), xytext=(6, 0), textcoords='offset points', fontsize=7, color=INK2, va='center')
    ax.set_xticks(range(len(order))); ax.set_xticklabels([SHORT[g].replace('Gain-matched', 'Gain-\nmatched') for g in order]); ax.set_xlim(-0.6, len(order)-0.4)
    ax.set_ylabel(yl); ax.set_title(ti, loc='left'); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_ylim(bottom=0)
axs[0].text(2.0, 0.09, 'circuit ≈ 9×\nlower', ha='center', fontsize=6.8, color=INK2)
axs[1].text(0.5, 3.0, 'q2c amplifies the\ncircuit output ~2\u00d7', ha='center', fontsize=6.8, color=INK2)
fig.text(0.99, -0.02, '(b) and (c) were measured for the quantum models and plain twins (Cell 3b); (a) also shows the trained gain-matched twins.', ha='right', fontsize=6.6, color=INK2)
fig.tight_layout(w_pad=1.2); save(fig, 'Fig_B_mechanism_end_to_end')

# ---------------- Figure C: input gradient predicts the drop ----------------
fig, ax = plt.subplots(figsize=(3.4, 2.8))
for g in ('T', 'Q'):
    ks = [k for k in c3b if grp(k) == g]
    ax.scatter([c3b[k][2] for k in ks], [drop_all[k] for k in ks], s=38, marker=MRK[g], facecolor=COL[g], edgecolor=INK, lw=0.7, zorder=3, label=NAME[g])
    off = {'T105': (0, -10, 'center'), 'T102': (-2, 9, 'center')}
    for k in ks:
        dx, dy, ha = off.get(k, (5, -1, 'left'))
        ax.annotate(k, (c3b[k][2], drop_all[k]), xytext=(dx, dy), textcoords='offset points', fontsize=6.6, color=INK2, va='center', ha=ha)
tk = [k for k in c3b if grp(k) == 'T']; xs = np.array([c3b[k][2] for k in tk]); ys = np.array([drop_all[k] for k in tk])
b, a = np.polyfit(xs, ys, 1); xx = np.linspace(0.1, 0.45, 10)
ax.plot(xx, a + b*xx, color=COL['T'], lw=1.2, ls='--', zorder=2)
ax.text(0.455, 0.19, 'twins: least-squares fit', fontsize=6.6, color=INK2, ha='right')
ax.set_xlabel('Input-gradient size, ε · ‖∇$_x$ BCE‖$_1$'); ax.set_ylabel('AUROC drop (all classes)')
ax.set_xlim(0.08, 0.48); ax.set_ylim(0.03, 0.27); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(loc='lower right', frameon=False, handletextpad=0.3)
fig.tight_layout(); save(fig, 'Fig_C_gradient_vs_drop')

# ---------------- Figure D: robustness vs clean accuracy ----------------
fig, ax = plt.subplots(figsize=(3.4, 2.8))
for g in ORDER:
    ks = [k for k in clean if grp(k) == g]
    ax.scatter([clean[k] for k in ks], [drop_all[k] for k in ks], s=38, marker=MRK[g], facecolor=COL[g], edgecolor=INK, lw=0.7, zorder=3, label=NAME[g])
ax.annotate('Q-orig', (clean['Q-orig'], drop_all['Q-orig']), xytext=(5, 0), textcoords='offset points', fontsize=6.6, color=INK2, va='center')
ax.set_xlabel('Clean macro AUROC (E500)'); ax.set_ylabel('AUROC drop under attack')
ax.set_ylim(0, 0.36); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(loc='upper left', frameon=False, handletextpad=0.3)
fig.tight_layout(); save(fig, 'Fig_D_clean_vs_robust')

# ---------------- Figure E: design of the three cores ----------------
fig, ax = plt.subplots(figsize=(7.0, 2.5)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(2.5, 41)
def box(x, y, w, h, txt, fc='#ffffff', ec=INK, lw=1.0, fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=ec, lw=lw))
    ax.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=fs, color=INK, fontweight='bold' if bold else 'normal')
def arr(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=8, lw=1.0, color=INK))
box(1, 16, 11, 8, 'Clinical +\ndermoscopic\nimages')
box(15, 16, 11, 8, 'CNN encoder\n(per view)')
box(29, 16, 11, 8, 'c2q\n256→128→10\ntanh')
arr(12.6, 20, 14.6, 20); arr(26.6, 20, 28.6, 20)
cores = [(30, 'Quantum circuit\n10 qubits × 5 layers\n150 parameters', COL['Q']),
         (17, 'Plain twin\n10→7→10 tanh\n157 parameters', COL['T']),
         (4, 'Gain-matched twin\ng × (10→7→10 tanh)\ng = 0.1065 (fixed)', COL['G'])]
for y, t, c in cores:
    box(45, y, 19, 8.5, t, fc=c+'33', ec=c, lw=1.4)
    arr(40.6, 20, 44.6, y+4.25); arr(64.6, y+4.25, 68.6, 20)
box(69, 16, 11, 8, 'q2c\n10→256→512\nLayerNorm')
box(84, 14, 15, 12, 'ACRM reasoning\n+ MONET scores\n→ 11-class\ndiagnosis')
arr(80.6, 20, 83.6, 20)
ax.text(54.5, 39.5, 'Only the core changes; everything else, the data split and the training recipe are identical', ha='center', fontsize=7.2, color=INK2)
fig.tight_layout(); save(fig, 'Fig_E_controlled_design')
print('done')
