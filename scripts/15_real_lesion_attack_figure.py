# ================================================================
# PAPER 2 - STEP 13: REAL-IMAGE FIGURE - the same lesions attacked against a plain twin, a gain-matched twin and a quantum model
# One representative per family = the model with the MEDIAN attack drop in its group (Step 12): plain twin T102,
# gain-matched twin G302, quantum Q201 (Q-orig is the outlier, so it is not used as the representative).
# Lesions are drawn at random (fixed seed 2026) from the 500-lesion set: one MEL, BCC, NV, SCCKA, BKL, AKIEC - no cherry-picking.
# Attack: exactly the Step 6/9/12 protocol (eps 8/255, 20 steps, BCE and margin, the stronger of the two per lesion).
# Inputs: milkydatset, skinmilk, qseeds-results, twin-results, gtwin-results. Accelerator OFF is fine (~3-6 min on CPU).
# ================================================================
import subprocess, sys, os, json, time, glob, itertools, warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_QUBITS, N_LAYERS = 10, 5
IMG_SIZE = 224
N_EVAL   = 500
BATCH    = 6
EPS_I    = 8
STEPS    = 20
RESTARTS = 1
KINDS    = ['bce', 'margin']
DS = '/kaggle/input/datasets/cvaravinda'
PICK_CLASSES = ['MEL', 'BCC', 'NV', 'SCCKA', 'BKL', 'AKIEC']
FIG_SEED = 2026
OUT = '/kaggle/working/step13'
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
CLASSES = ['AKIEC','BCC','BEN_OTH','BKL','DF','INF','MAL_OTH','MEL','NV','SCCKA','VASC']
MONET_FEATURES = ['MONET_ulceration_crust','MONET_hair','MONET_vasculature_vessels',
    'MONET_erythema','MONET_pigmented',
    'MONET_gel_water_drop_fluid_dermoscopy_liquid',
    'MONET_skin_markings_pen_ink_purple_pen']
MEAN = torch.tensor([0.485,0.456,0.406], device=device).view(1,3,1,1)
STD  = torch.tensor([0.229,0.224,0.225], device=device).view(1,3,1,1)

# ---------------- exact GPU state-vector simulator of the 10-qubit circuit (verified against PennyLane in Step 8c) ----
_TAB = {}
def _tables(dev):
    if dev in _TAB: return _TAB[dev]
    n = N_QUBITS; idx = np.arange(2**n)
    bits = ((idx[:, None] >> (n-1-np.arange(n))[None, :]) & 1).astype(np.int64)
    b = bits.copy(); sign = np.ones(2**n)
    for i in range(n): b[:, (i+1) % n] ^= b[:, i]
    for i in range(0, n-2, 2): b[:, i+2] ^= b[:, i]
    for i in range(n//2): sign *= np.where((b[:, i] & b[:, i+n//2]) == 1, -1.0, 1.0)
    newidx = (b * (1 << (n-1-np.arange(n)))[None, :]).sum(1)
    inv = np.empty_like(newidx); inv[newidx] = idx
    t = (torch.tensor(sign, dtype=torch.float32, device=dev), torch.tensor(inv, dtype=torch.long, device=dev),
         torch.tensor(1 - 2*bits, dtype=torch.float32, device=dev))
    _TAB[dev] = t; return t
def _unitaries(w):
    a, b, c = w[..., 0]/2, w[..., 1]/2, w[..., 2]/2
    z = torch.zeros_like(a)
    def m(r00, r01, r10, r11): return torch.stack([torch.stack([r00, r01], -1), torch.stack([r10, r11], -1)], -2)
    RX = torch.complex(m(a.cos(), z, z, a.cos()), m(z, -a.sin(), -a.sin(), z))
    RY = torch.complex(m(b.cos(), -b.sin(), b.sin(), b.cos()), torch.zeros(*b.shape, 2, 2, dtype=b.dtype, device=b.device))
    RZ = torch.complex(m(c.cos(), z, z, c.cos()), m(-c.sin(), z, z, c.sin()))
    return (RZ @ RY @ RX).to(torch.complex64)
def sim_circuit(x, w):
    n, B = N_QUBITS, x.shape[0]; dev = x.device
    sign, inv, zs = _tables(dev)
    q = torch.stack([(x*np.pi/2).cos(), (x*np.pi/2).sin()], -1)
    psi = q[:, 0]
    for i in range(1, n): psi = psi.unsqueeze(-1) * q[:, i].reshape(B, *([1]*i), 2)
    psi = psi.to(torch.complex64)
    U = _unitaries(w.float())
    for l in range(N_LAYERS):
        for i in range(n):
            psi = torch.movedim(torch.tensordot(psi, U[l, i], dims=([1+i], [1])), -1, 1+i)
        psi = ((psi.reshape(B, -1) * sign)[:, inv]).reshape(B, *([2]*n))
    H = (torch.tensor([[1, 1], [1, -1]], dtype=torch.complex64, device=dev) / np.sqrt(2))
    for i in range(n):
        psi = torch.movedim(torch.tensordot(psi, H, dims=([1+i], [1])), -1, 1+i)
    p = psi.real**2 + psi.imag**2
    return p.reshape(B, -1) @ zs

class QFE(nn.Module):
    def __init__(self, out=512):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3,64,3,stride=2,padding=1),nn.BatchNorm2d(64),nn.GELU(),
            nn.Conv2d(64,128,3,stride=2,padding=1),nn.BatchNorm2d(128),nn.GELU(),
            nn.Conv2d(128,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),
            nn.Conv2d(256,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),
            nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.c2q = nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,N_QUBITS),nn.Tanh())
        self.qw  = nn.Parameter(torch.randn(N_LAYERS,N_QUBITS,3)*0.1)
        self.q2c = nn.Sequential(nn.Linear(N_QUBITS,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,out),nn.LayerNorm(out))
    def forward(self, x):
        qo = sim_circuit(self.c2q(self.enc(x)), self.qw)
        return self.q2c(qo.to(device=x.device, dtype=x.dtype))
class ACRM(nn.Module):
    def __init__(self, fd=512, nc=7, cd=256, ncls=11, do=0.2):
        super().__init__()
        self.nc = nc
        self.proj = nn.Sequential(nn.Linear(fd,cd*2),nn.GELU(),nn.Dropout(do),nn.Linear(cd*2,cd),nn.LayerNorm(cd))
        self.menc = nn.Sequential(nn.Linear(nc,cd),nn.GELU(),nn.Linear(cd,cd),nn.LayerNorm(cd))
        self.gates = nn.ModuleList([nn.Sequential(nn.Linear(cd*2,cd),nn.GELU(),nn.Linear(cd,cd),nn.Sigmoid()) for _ in range(nc)])
        self.gru = nn.GRU(cd,cd,num_layers=2,batch_first=True,dropout=do)
        self.attn = nn.MultiheadAttention(cd,8,dropout=do,batch_first=True)
        self.cscorer = nn.Linear(cd,1)
        self.diaghead = nn.Sequential(nn.Linear(cd*2,cd),nn.GELU(),nn.Dropout(do),nn.Linear(cd,ncls),nn.Sigmoid())
        self.archead = nn.Sequential(nn.Linear(cd,64),nn.GELU(),nn.Linear(64,1),nn.Sigmoid())
    def forward(self, cf, df_, mo):
        cp = self.proj(cf); dp = self.proj(df_); me = self.menc(mo)
        gated = [self.gates[i](torch.cat([cp, me*mo[:,i:i+1]], dim=-1))*me for i in range(self.nc)]
        out, h = self.gru(torch.stack(gated, dim=1)); final = h[-1]
        fused,_ = self.attn(cp.unsqueeze(1), dp.unsqueeze(1), dp.unsqueeze(1))
        act = torch.softmax(self.cscorer(out).squeeze(-1), dim=-1)
        comb = torch.cat([final, fused.squeeze(1)], dim=-1)
        return {'diagnosis': self.diaghead(comb), 'concept_activations': act, 'arc_score': self.archead(final)}
class QuantumARC_v3(nn.Module):
    def __init__(self):
        super().__init__()
        self.qfe_c = QFE(); self.qfe_d = QFE(); self.acrm = ACRM()
    def forward(self, ci, di, mo):
        co = self.acrm(self.qfe_c(ci), self.qfe_d(di), mo)
        do = self.acrm(self.qfe_d(di), self.qfe_c(ci), mo)
        return co, do
def fwd(m, ci, di, mo):
    return m((ci-MEAN)/STD, (di-MEAN)/STD, mo)[0]['diagnosis']

# ---------------- data: the SAME 500 lesions as Step 6 (same selection code and seed) ----------------
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
BASE_PATH  = '/kaggle/input/datasets/cvaravinda/milkydatset/MILK10_2024'
SKIN_PATH  = '/kaggle/input/datasets/cvaravinda/skinmilk/MILK10_2024'
TRAIN_PATH = f'{SKIN_PATH}/MILK10k_Training_Input/MILK10k_Training_Input'
gt_df = pd.read_csv(f'{BASE_PATH}/MILK10k_Training_GroundTruth.csv')
tmeta = pd.read_csv(f'{BASE_PATH}/MILK10k_Training_Metadata.csv')
df = tmeta.merge(gt_df, on='lesion_id', how='left')
df['image_path'] = df.apply(lambda r: os.path.join(TRAIN_PATH, r['lesion_id'], f"{r['isic_id']}.jpg"), axis=1)
df = df[df['image_path'].apply(os.path.exists)].copy()
tl, vl = train_test_split(df['lesion_id'].unique(), test_size=0.15, random_state=42)
val_split = df[df['lesion_id'].isin(vl)]
lab = val_split.groupby('lesion_id', sort=False)[CLASSES].first()
cnt = lab.sum(0); rare = [c for c in CLASSES if cnt[c] <= 40]
pick = list(lab.index[(lab[rare].sum(1) > 0).values]) if rare else []
rng0 = np.random.default_rng(0); rng0.shuffle(pick); pick = pick[:int(0.7*N_EVAL)]
rest = [l for l in lab.index if l not in set(pick)]
rng0.shuffle(rest)
pick = pick + rest[:max(0, N_EVAL-len(pick))]
sub = val_split[val_split['lesion_id'].isin(pick)]
def load_img(path):
    try:
        im = Image.open(path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
        return torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/255.
    except Exception:
        return torch.zeros(3, IMG_SIZE, IMG_SIZE)
CI=[];DI=[];MO=[];LB=[]
print('loading', sub['lesion_id'].nunique(), 'lesions ...', flush=True)
for lid, d in sub.groupby('lesion_id', sort=False):
    if len(CI) % 50 == 0: print(f'  loaded {len(CI)} / {sub["lesion_id"].nunique()}  ({(time.time()-T0)/60:.1f} min)', flush=True)
    cl = d[d['image_type']=='clinical: close-up']; dm = d[d['image_type']=='dermoscopic']
    CI.append(load_img(cl['image_path'].values[0]) if len(cl) else torch.zeros(3,IMG_SIZE,IMG_SIZE))
    DI.append(load_img(dm['image_path'].values[0]) if len(dm) else torch.zeros(3,IMG_SIZE,IMG_SIZE))
    MO.append(torch.tensor(d[MONET_FEATURES].mean().values.astype(np.float32)))
    LB.append(torch.tensor(d[CLASSES].iloc[0].values.astype(np.float32)))
CI=torch.stack(CI); DI=torch.stack(DI); MO=torch.stack(MO); LB=torch.stack(LB)
Y = LB.numpy(); n = len(CI)
print(f'data: {n} lesions | classes present: {int((LB.sum(0)>0).sum())}/11 | positives per class: {LB.sum(0).int().tolist()}')

# ---------------- choose the lesions (random, fixed seed, one per class) ----------------
fx_rng = np.random.default_rng(FIG_SEED); fx_idx = []
for c in PICK_CLASSES:
    cand = np.where(Y[:, CLASSES.index(c)] == 1)[0]
    fx_idx.append(int(fx_rng.choice(cand)))
print('chosen lesions (index in E500):', dict(zip(PICK_CLASSES, fx_idx)))
xc0, xd0, mo0, y0 = CI[fx_idx].to(device), DI[fx_idx].to(device), MO[fx_idx].to(device), LB[fx_idx].to(device)

# ---------------- models: one per family (median attack drop in Step 12) ----------------
class TCore(nn.Module):
    def __init__(s_, gain=None):
        super().__init__(); s_.f = nn.Sequential(nn.Linear(10,7), nn.Tanh(), nn.Linear(7,10), nn.Tanh())
        if gain is not None: s_.register_buffer('gain', torch.tensor(gain))
        s_.g = gain is not None
    def forward(s_, q): return s_.gain * s_.f(q) if s_.g else s_.f(q)
class TQFE(nn.Module):
    def __init__(self, gain=None, out=512):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3,64,3,stride=2,padding=1),nn.BatchNorm2d(64),nn.GELU(),
            nn.Conv2d(64,128,3,stride=2,padding=1),nn.BatchNorm2d(128),nn.GELU(),
            nn.Conv2d(128,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),
            nn.Conv2d(256,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),
            nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.c2q = nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,10),nn.Tanh())
        self.core = TCore(gain)
        self.q2c = nn.Sequential(nn.Linear(10,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,out),nn.LayerNorm(out))
    def forward(self, x): return self.q2c(self.core(self.c2q(self.enc(x))))
class TwinARCx(nn.Module):
    def __init__(self, gain=None):
        super().__init__(); self.qfe_c = TQFE(gain); self.qfe_d = TQFE(gain); self.acrm = ACRM()
    def forward(self, ci, di, mo):
        co = self.acrm(self.qfe_c(ci), self.qfe_d(di), mo); do = self.acrm(self.qfe_d(di), self.qfe_c(ci), mo)
        return co, do
def fx_find(ds, fname):
    h = glob.glob(f'{DS}/{ds}/{fname}') or glob.glob(f'{DS}/{ds}/**/{fname}', recursive=True)
    assert h, f'{fname} not found under {DS}/{ds} - attach that dataset'
    return h[0]
def fx_load(m, path):
    m.load_state_dict(torch.load(path, map_location=device, weights_only=False)['model']); m.to(device).eval()
    for p_ in m.parameters(): p_.requires_grad_(False)
    return m
FX = {'Plain twin (T102)': fx_load(TwinARCx(), fx_find('twin-results', 'twin_s102_best.pth')),
      'Gain-matched twin (G302)': fx_load(TwinARCx(0.1065), fx_find('gtwin-results', 'gtwin_s302_best.pth')),
      'Quantum (Q201)': fx_load(QuantumARC_v3(), fx_find('qseeds-results', 'qarc_s201_best.pth'))}

def fx_loss(p, y, kind):
    p = p.clamp(1e-6, 1-1e-6); z = torch.log(p/(1-p))
    if kind == 'bce': return F.binary_cross_entropy_with_logits(z, y, reduction='none').sum(1)
    t = y.argmax(1); zt = z.gather(1, t[:,None]).squeeze(1)
    return z.masked_fill(F.one_hot(t, z.shape[1]).bool(), -1e9).max(1).values - zt
def fx_pgd(m, ci, di, mo, y, eps, kind, steps=STEPS):
    torch.manual_seed(0); a = eps/4
    xc = (ci + torch.empty_like(ci).uniform_(-eps, eps)).clamp(0,1); xd = (di + torch.empty_like(di).uniform_(-eps, eps)).clamp(0,1)
    best_c, best_d = ci.clone(), di.clone(); best_l = torch.full((ci.shape[0],), -1e9, device=ci.device)
    for _ in range(steps + 1):
        xc.requires_grad_(True); xd.requires_grad_(True)
        with torch.backends.cudnn.flags(enabled=False):
            l = fx_loss(fwd(m, xc, xd, mo), y, kind); g_c, g_d = torch.autograd.grad(l.sum(), [xc, xd])
        with torch.no_grad():
            up = l > best_l; best_l = torch.where(up, l, best_l); best_c[up] = xc[up]; best_d[up] = xd[up]
            xc = torch.min(torch.max(xc + a*g_c.sign(), ci-eps), ci+eps).clamp(0,1).detach()
            xd = torch.min(torch.max(xd + a*g_d.sign(), di-eps), di+eps).clamp(0,1).detach()
    return best_c.detach(), best_d.detach()
tcls = y0.argmax(1)
R = {}
for name, m in FX.items():
    with torch.no_grad(): pc = fwd(m, xc0, xd0, mo0)
    cand = []
    for kind in KINDS:
        ac, ad = fx_pgd(m, xc0, xd0, mo0, y0, EPS_I/255, kind)
        with torch.no_grad(): pa = fwd(m, ac, ad, mo0)
        cand.append((pa, ac, ad))
    # per lesion keep the attack that lowers the true-class probability more
    ptrue = torch.stack([c_[0].gather(1, tcls[:,None]).squeeze(1) for c_ in cand])        # (2, L)
    pick = ptrue.argmin(0)
    pa = torch.stack([cand[int(pick[i])][0][i] for i in range(len(fx_idx))])
    ad = torch.stack([cand[int(pick[i])][2][i] for i in range(len(fx_idx))])
    R[name] = {'p_clean': pc.cpu().numpy(), 'p_adv': pa.cpu().numpy(), 'adv_derm': ad.cpu().numpy()}
    print(f'{name:26s} attacked', flush=True)

# ---------------- table ----------------
print(f'\n==== true-class probability, clean -> attacked (eps {EPS_I}/255) ====')
print(f'{"lesion":7s} ' + ' | '.join(f'{k:>26s}' for k in FX))
for i, c in enumerate(PICK_CLASSES):
    t = int(tcls[i]); row = []
    for k in FX:
        pc, pa = R[k]['p_clean'][i], R[k]['p_adv'][i]
        top = CLASSES[int(pa.argmax())]
        row.append(f'{pc[t]:.2f} -> {pa[t]:.2f} (top {top:7s})')
    print(f'{c:7s} ' + ' | '.join(f'{r:>26s}' for r in row))

# ---------------- figure ----------------
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'savefig.dpi': 300, 'pdf.fonttype': 42})
COLS = {'Plain twin (T102)': '#f47230', 'Gain-matched twin (G302)': '#00b894', 'Quantum (Q201)': '#257de0'}
HATCH = {'Plain twin (T102)': '', 'Gain-matched twin (G302)': '//', 'Quantum (Q201)': '..'}
L = len(fx_idx); names = list(FX)
fig, axs = plt.subplots(L, 6, figsize=(7.2, 1.22*L+0.6), gridspec_kw={'width_ratios': [1, 1, 1, 1, 1, 1.45], 'wspace': 0.06, 'hspace': 0.08})
def fx_img(t): return np.clip(np.transpose(t, (1, 2, 0)), 0, 1)
for i in range(L):
    t = int(tcls[i]); clean_d = DI[fx_idx[i]].numpy()
    axs[i, 0].imshow(fx_img(clean_d)); axs[i, 1].imshow(fx_img(R['Quantum (Q201)']['adv_derm'][i]))
    for j, k in enumerate(names):
        d = (R[k]['adv_derm'][i] - clean_d) / (EPS_I/255)                        # in [-1, 1]
        axs[i, 2+j].imshow(fx_img(0.5 + 0.5*d))
    for j in range(5): axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
    axs[i, 0].set_ylabel(PICK_CLASSES[i], fontsize=8, fontweight='bold', rotation=0, ha='right', va='center')
    ax = axs[i, 5]; yy = np.arange(len(names))[::-1]
    for j, k in enumerate(names):
        pc, pa = R[k]['p_clean'][i][t], R[k]['p_adv'][i][t]
        ax.barh(yy[j], pc, height=0.62, color='white', edgecolor='#191919', lw=0.7)
        ax.barh(yy[j], pa, height=0.62, color=COLS[k], edgecolor='#191919', lw=0.7, hatch=HATCH[k])
        ax.text(1.04, yy[j], f'{pc:.2f}→{pa:.2f}', va='center', fontsize=6.4, color='#191919')
    ax.set_xlim(0, 1.5); ax.set_xticks([0, 0.5, 1]); ax.set_ylim(-0.6, len(names)-0.4); ax.set_yticks([])
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(axis='x', labelsize=6.3)
    if i < L-1: ax.set_xticklabels([])
axs[-1, 5].set_xlabel('P(true diagnosis)\noutline = clean, fill = attacked', fontsize=6.6)
from matplotlib.patches import Patch
axs[0, 5].legend(handles=[Patch(facecolor=COLS[k], edgecolor='#191919', hatch=HATCH[k], label=k.split(' (')[0]) for k in names], loc='lower left', bbox_to_anchor=(0.0, 1.02), fontsize=6.2, frameon=False, handlelength=1.4, borderaxespad=0)
for j, t_ in enumerate(['Clean\n(dermoscopic)', 'Attacked\n(vs quantum)', 'Perturbation\nplain twin', 'Perturbation\ngain-matched', 'Perturbation\nquantum']):
    axs[0, j].set_title(t_, fontsize=7.2)
fig.text(0.5, 0.035,  f'Perturbations are scaled from −{EPS_I}/255 (black) to +{EPS_I}/255 (white); each model is attacked separately with the same budget. '
         f'Lesions drawn at random (seed {FIG_SEED}).', ha='center', va='top', fontsize=6.3, color='#555555')
os.makedirs(OUT, exist_ok=True)
fig.savefig(f'{OUT}/Fig_F_real_lesions_attack.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/Fig_F_real_lesions_attack.png', bbox_inches='tight')
np.savez_compressed(f'{OUT}/fig_f_data.npz', idx=np.array(fx_idx), classes=np.array(PICK_CLASSES),
                    clean_derm=DI[fx_idx].numpy(), **{f'{k.split("(")[1][:-1]}_{f}': R[k][f] for k in R for f in R[k]})
import shutil; shutil.make_archive('/kaggle/working/step13_figure', 'zip', OUT)
print('\nsaved Fig_F_real_lesions_attack.pdf/.png and fig_f_data.npz -> download /kaggle/working/step13_figure.zip from Output and send it to me')
print('minutes used:', round((time.time()-T0)/60, 1))
