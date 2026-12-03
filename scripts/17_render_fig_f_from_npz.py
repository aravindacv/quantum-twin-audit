"""Re-render Figure F from the Step 13 arrays (fig_f_data.npz). Print-safe: grayscale perturbation maps."""
import os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'savefig.dpi': 300, 'pdf.fonttype': 42})
C = ['AKIEC','BCC','BEN_OTH','BKL','DF','INF','MAL_OTH','MEL','NV','SCCKA','VASC']
z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'real_lesions', 'fig_f_data.npz'))
cls = [str(c) for c in z['classes']]; L = len(cls); EPS = 8/255
M = [('T102', 'Plain twin', '#f47230', ''), ('G302', 'Gain-matched twin', '#00b894', '//'), ('Q201', 'Quantum', '#257de0', '..')]
img = lambda t: np.clip(np.transpose(t, (1, 2, 0)), 0, 1)

fig, axs = plt.subplots(L, 6, figsize=(7.2, 1.22*L+0.7), gridspec_kw={'width_ratios': [1, 1, 1, 1, 1, 1.45], 'wspace': 0.06, 'hspace': 0.1})
for i, c in enumerate(cls):
    t = C.index(c); clean = z['clean_derm'][i]
    axs[i, 0].imshow(img(clean)); axs[i, 1].imshow(img(z['Q201_adv_derm'][i]))
    for j, (k, _, _, _) in enumerate(M):
        d = (z[f'{k}_adv_derm'][i] - clean).mean(0) / EPS          # channel-mean signed perturbation, in [-1, 1]
        axs[i, 2+j].imshow(d, cmap='gray', vmin=-1, vmax=1)
    for j in range(5): axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
    pred = {C[z[f'{k}_p_clean'][i].argmax()] for k, *_ in M}
    sub = '' if pred == {c} else '\n(clean: ' + '/'.join(sorted(pred)) + ')'
    axs[i, 0].set_ylabel(c + sub, fontsize=7.6, fontweight='bold', rotation=0, ha='right', va='center', linespacing=1.3)
    ax = axs[i, 5]; yy = np.arange(3)[::-1]
    for j, (k, _, col, h) in enumerate(M):
        pc, pa = z[f'{k}_p_clean'][i][t], z[f'{k}_p_adv'][i][t]
        ax.barh(yy[j], pc, height=0.62, color='white', edgecolor='#191919', lw=0.7)
        ax.barh(yy[j], pa, height=0.62, color=col, edgecolor='#191919', lw=0.7, hatch=h)
        ax.text(1.04, yy[j], f'{pc:.2f}→{pa:.2f}', va='center', fontsize=6.4, color='#191919')
    ax.set_xlim(0, 1.5); ax.set_xticks([0, 0.5, 1]); ax.set_ylim(-0.6, 2.6); ax.set_yticks([])
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(axis='x', labelsize=6.3)
    if i < L-1: ax.set_xticklabels([])
axs[-1, 5].set_xlabel('P(true diagnosis)\noutline = clean, fill = attacked', fontsize=6.6)
axs[0, 5].legend(handles=[Patch(facecolor=col, edgecolor='#191919', hatch=h, label=n) for _, n, col, h in M],
                 loc='lower left', bbox_to_anchor=(0.0, 1.02), fontsize=6.2, frameon=False, handlelength=1.4, borderaxespad=0)
for j, t_ in enumerate(['Clean\n(dermoscopic)', 'Attacked\n(vs quantum)', 'Perturbation\nplain twin', 'Perturbation\ngain-matched', 'Perturbation\nquantum']):
    axs[0, j].set_title(t_, fontsize=7.2)
drops = {k: np.mean([z[f'{k}_p_clean'][i][C.index(c)] - z[f'{k}_p_adv'][i][C.index(c)] for i, c in enumerate(cls)]) for k, *_ in M}
fig.text(0.5, 0.035, 'Perturbation maps: channel-mean change, black = −8/255, white = +8/255. Each model is attacked separately with the same budget; '
         'lesions drawn at random (seed 2026).\nMean fall in P(true diagnosis) over these six lesions: '
         + ', '.join(f'{n.lower()} {drops[k]:.3f}' for k, n, *_ in M) + '.', ha='center', va='top', fontsize=6.3, color='#555555', linespacing=1.4)
fig.savefig('Fig_F_real_lesions_attack.pdf', bbox_inches='tight'); fig.savefig('Fig_F_real_lesions_attack.png', bbox_inches='tight')
print(drops)
