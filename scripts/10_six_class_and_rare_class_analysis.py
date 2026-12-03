# ===== CELL 2: six-class model-level test, per-class bootstrap CIs, rare-class table (analysis only, CPU, ~1-2 min) =====
# Needs only the saved E500 attack files: step6-results (original quantum + twins 101-105) and step9-results (qnew201/202).
import os, glob, json, itertools
import numpy as np
from scipy.stats import rankdata
C2_ROOT = os.environ.get('C2_ROOT', '/kaggle/input')
C2_OUT  = os.environ.get('C2_OUT', '/kaggle/working')
C2_B    = int(os.environ.get('C2_B', '2000'))
CLASSES = ['AKIEC','BCC','BEN_OTH','BKL','DF','INF','MAL_OTH','MEL','NV','SCCKA','VASC']
SIX  = [0, 1, 3, 7, 8, 9]            # AKIEC BCC BKL MEL NV SCCKA (>=10 positives in E500)
RARE = [2, 4, 5, 6, 10]              # BEN_OTH DF INF MAL_OTH VASC (2-8 positives)
MODELS = [('Q-orig','quantum','s6'), ('Q201','qnew201','s9'), ('Q202','qnew202','s9')] + [(f'T{s}', f'twin{s}', 's6') for s in range(101,106)]
QN = ['Q-orig','Q201','Q202']; TN = [m[0] for m in MODELS[3:]]

def c2_find(name):
    hits = glob.glob(f'{C2_ROOT}/**/{name}', recursive=True)
    if not hits: raise SystemExit(f'folder {name} not found under {C2_ROOT}')
    return hits[0]
D6, D9 = c2_find('step6-results'), c2_find('step9-results')
def c2_load(folder, key, kind):
    z = [np.load(f'{folder}/{key}_{kind}_{c}.npz') for c in range(5)]
    return {k: np.concatenate([a[k] for a in z]) for k in ('y','clean','adv')}
DATA = {}
for lab, key, src in MODELS:
    d = {k: c2_load(D6 if src=='s6' else D9, key, k) for k in ('bce','margin')}
    DATA[lab] = d
y = DATA['Q-orig']['bce']['y']
for lab in DATA:
    for k in ('bce','margin'):
        assert np.array_equal(DATA[lab][k]['y'], y), f'{lab}/{k}: lesions differ -> not comparable'
        assert np.allclose(DATA[lab][k]['clean'], DATA[lab]['bce']['clean'], atol=1e-5), f'{lab}: clean scores differ between attacks'
n = len(y)
print(f'{n} lesions | positives per class: {y.sum(0).astype(int).tolist()} | labels per lesion min/max: {int(y.sum(1).min())}/{int(y.sum(1).max())} (1/1 = single-label data)')

def c2_auc(yc, s):                  # rank-based one-vs-rest AUROC; nan if a class is absent
    npos = yc.sum(); nneg = len(yc) - npos
    if npos == 0 or nneg == 0: return np.nan
    r = rankdata(s)
    return (r[yc == 1].sum() - npos*(npos+1)/2) / (npos*nneg)
def c2_aucs(yy, ss, cls): return np.array([c2_auc(yy[:,c], ss[:,c]) for c in cls])

# ---- A) reproduction check: macro over all classes present, worse of BCE/margin (paper definition) ----
ALL = [c for c in range(11) if 0 < y[:,c].sum() < n]
SEL, MACRO = {}, {}
print('\n==== A) CHECK vs paper (E500, 8/255, macro over all classes, worse of the two losses) ====')
for lab in DATA:
    cl = np.nanmean(c2_aucs(y, DATA[lab]['bce']['clean'], ALL))
    dr = {k: cl - np.nanmean(c2_aucs(y, DATA[lab][k]['adv'], ALL)) for k in ('bce','margin')}
    SEL[lab] = max(dr, key=dr.get); MACRO[lab] = dr[SEL[lab]]
    print(f'{lab:7s} clean {cl:.4f} | drop bce {dr["bce"]:.4f} margin {dr["margin"]:.4f} -> worst = {SEL[lab]:6s} {MACRO[lab]:.4f}')
print('paper:  Q-orig 0.0609, Q201 0.1248, Q202 0.1533; twins 0.2450 0.2058 0.1739 0.2346 0.2018')

# per-model scores with the attack selected above (selection made at macro level, as in the paper)
CL  = {lab: DATA[lab]['bce']['clean'] for lab in DATA}
ADV = {lab: DATA[lab][SEL[lab]]['adv'] for lab in DATA}
def c2_drops(yy, idx, cls):         # -> [models, classes]
    return np.array([[c2_auc(yy[idx][:,c], CL[l][idx][:,c]) - c2_auc(yy[idx][:,c], ADV[l][idx][:,c]) for c in cls] for l in DATA])
full = np.arange(n)
D6C = c2_drops(y, full, SIX)                       # six-class drops per model/class
six = D6C.mean(1)
labs = list(DATA)
print('\n==== B) SIX WELL-POPULATED CLASSES (AKIEC BCC BKL MEL NV SCCKA), mean AUROC drop per model ====')
for l, v in zip(labs, six): print(f'{l:7s} {v:.4f}')
qi = [labs.index(q) for q in QN]; ti = [labs.index(t) for t in TN]
tm, ts = six[ti].mean(), six[ti].std(ddof=1)
print(f'twin mean {tm:.4f} SD {ts:.4f} | threshold (mean - 2 SD) {tm-2*ts:.4f}')
for q, i in zip(QN, qi):
    print(f'{q:7s} drop {six[i]:.4f} | {100*(1-six[i]/tm):.0f}% below twin mean | below every twin: {bool(six[i] < six[ti].min())} | meets mean-2SD rule: {bool(six[i] < tm-2*ts)}')
def c2_perm(v):                      # exact one-sided permutation test, 3 vs 5 models, statistic = mean(Q) - mean(T)
    obs = v[qi].mean() - v[ti].mean(); allm = np.arange(8); cnt = 0; tot = 0
    for comb in itertools.combinations(allm, 3):
        rest = [m for m in allm if m not in comb]
        cnt += (v[list(comb)].mean() - v[rest].mean()) <= obs + 1e-12; tot += 1
    return obs, cnt/tot, cnt, tot
macro_vec = np.array([MACRO[l] for l in labs])
for nm, v in (('all-class macro (should be 1/56 = 0.0179)', macro_vec), ('SIX-CLASS mean', six)):
    o, p, c, t = c2_perm(v); print(f'permutation test, {nm}: mean(Q)-mean(T) = {o:.4f}, p = {c}/{t} = {p:.4f}')

# ---- C) lesion-level bootstrap (same resamples for every model) ----
rng = np.random.default_rng(0)
BS = np.full((C2_B, len(labs), len(SIX)), np.nan)
for b in range(C2_B):
    idx = rng.integers(0, n, n)
    BS[b] = c2_drops(y, idx, SIX)
six_b = np.nanmean(BS, axis=2)                                   # [B, models]
print('\n==== C) six-class mean: bootstrap 95% CI of (quantum - twin mean), lesion resampling only (seed variation NOT included) ====')
out = {'six_class_drop': dict(zip(labs, six.tolist())), 'macro_drop': dict(zip(labs, macro_vec.tolist())), 'selected_attack': SEL}
for q, i in zip(QN, qi):
    d = six_b[:, i] - six_b[:, ti].mean(1); lo, hi = np.nanpercentile(d, [2.5, 97.5])
    print(f'{q:7s} diff {six[i]-tm:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]'); out[f'six_diff_{q}'] = [float(six[i]-tm), float(lo), float(hi)]
d = six_b[:, qi].mean(1) - six_b[:, ti].mean(1); lo, hi = np.nanpercentile(d, [2.5, 97.5])
print(f'mean(3 quantum) - mean(5 twins) = {six[qi].mean()-tm:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]')
print('\n==== C2) PER-CLASS drops (clean AUROC - adversarial AUROC), 95% bootstrap CI of (model - twin mean) ====')
print(f'{"class":7s} {"npos":>4s} | ' + ' | '.join(f'{q:>7s}' for q in QN) + ' |  twin mean (min-max)   | diff vs twin mean [95% CI] for Q-orig / Q201 / Q202')
for j, c in enumerate(SIX):
    td = D6C[ti, j]; cells = []
    for q, i in zip(QN, qi):
        dd = BS[:, i, j] - BS[:, ti, j].mean(1); lo, hi = np.nanpercentile(dd, [2.5, 97.5])
        cells.append(f'{D6C[i,j]-td.mean():+.3f} [{lo:+.3f},{hi:+.3f}]')
    print(f'{CLASSES[c]:7s} {int(y[:,c].sum()):4d} | ' + ' | '.join(f'{D6C[i,j]:7.3f}' for i in qi) + f' |  {td.mean():.3f} ({td.min():.3f}-{td.max():.3f}) | ' + ' ; '.join(cells))

# ---- D) rare classes, descriptive only ----
print('\n==== D) RARE CLASSES (2-8 positives): descriptive only, intervals would be meaningless ====')
DR = c2_drops(y, full, RARE)
print(f'{"class":8s} {"npos":>4s} | quantum drops (Q-orig, Q201, Q202)    | twin drops (min / mean / max)')
for j, c in enumerate(RARE):
    print(f'{CLASSES[c]:8s} {int(y[:,c].sum()):4d} | ' + ', '.join(f'{DR[i,j]:+.3f}' for i in qi) + f'   | {DR[ti,j].min():+.3f} / {DR[ti,j].mean():+.3f} / {DR[ti,j].max():+.3f}')
out['rare'] = {CLASSES[c]: {'npos': int(y[:,c].sum()), 'drops': dict(zip(labs, DR[:, j].tolist()))} for j, c in enumerate(RARE)}
os.makedirs(C2_OUT, exist_ok=True)
json.dump(out, open(f'{C2_OUT}/cell2_six_class_results.json', 'w'), indent=1)
print(f'\nsaved {C2_OUT}/cell2_six_class_results.json  (tiny; paste the output above back to me, no download needed)')