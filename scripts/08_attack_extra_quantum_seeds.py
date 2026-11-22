# ================================================================
# PAPER 2 - STEP 9: ATTACK THE 2 NEW QUANTUM SEEDS ON THE 500-LESION SET, then re-test against the 5 twins
# Attack protocol identical to Step 6 (eps 8/255, BCE + margin, 20 steps x 1 restart, worst of the two).
# Inputs to attach: milkydatset, skinmilk, qseeds-results (qarc_s201_best.pth, qarc_s202_best.pth),
#                   step6-results (stored attacks of the original quantum model and the 5 twins on the same 500 lesions).
# Resumable per 100-lesion chunk. Runs on GPU (20-40 min) or CPU only (about 1-2 h).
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
CHUNK    = 100
BATCH    = 8
EPS_I    = 8
STEPS    = 20
RESTARTS = 1
KINDS    = ['bce', 'margin']
NEW_SEEDS = [201, 202]
TWIN_SEEDS = [101, 102, 103, 104, 105]
BOOT_B   = 1000
TIME_LIMIT_MIN = 300
OUT = '/kaggle/working/step9'
os.makedirs(OUT, exist_ok=True)
RES = f'{OUT}/results.jsonl'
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

# ---------------- stored attacks of the original quantum model and the 5 twins (Step 6) ----------------
def find_in(dataset_dir, fname):
    # search ONLY inside one small dataset folder (never walk all of /kaggle/input: it holds many large image datasets)
    h = glob.glob(f'{dataset_dir}/{fname}') or glob.glob(f'{dataset_dir}/**/{fname}', recursive=True)
    assert h, f'{fname} not found under {dataset_dir} (is the dataset attached?)'
    return h[0]
STORE = os.path.dirname(find_in('/kaggle/input/datasets/cvaravinda/step6-results', 'quantum_bce_0.npz'))
print('stored attacks folder:', STORE)
chunks = [(a, min(a+CHUNK, n)) for a in range(0, n, CHUNK)]

# ---------------- load the new quantum seeds ----------------
models = {}
for s in NEW_SEEDS:
    ck_path = find_in('/kaggle/input/datasets/cvaravinda/qseeds-results', f'qarc_s{s}_best.pth')
    m = QuantumARC_v3().to(device); m.load_state_dict(torch.load(ck_path, map_location=device, weights_only=False)['model']); m.eval()
    for p_ in m.parameters(): p_.requires_grad_(False)
    models[f'qnew{s}'] = m
print('new quantum models loaded:', sorted(models))

def macro_auroc(y, p):
    a = [roc_auc_score(y[:,c], p[:,c]) for c in range(y.shape[1]) if y[:,c].sum() > 0 and (1-y[:,c]).sum() > 0]
    return float(np.mean(a)) if a else float('nan')
@torch.no_grad()
def predict(m):
    out = []
    for i in range(0, n, BATCH):
        out.append(fwd(m, CI[i:i+BATCH].to(device), DI[i:i+BATCH].to(device), MO[i:i+BATCH].to(device)).cpu())
    return torch.cat(out).numpy()
def per_sample_loss(p, y, kind):
    p = p.clamp(1e-6, 1-1e-6); z = torch.log(p/(1-p))
    if kind == 'bce': return F.binary_cross_entropy_with_logits(z, y, reduction='none').sum(1)
    t = y.argmax(1); zt = z.gather(1, t[:,None]).squeeze(1)
    zo = z.masked_fill(F.one_hot(t, z.shape[1]).bool(), -1e9).max(1).values
    return zo - zt
def pgd_run(m, ci, di, mo, y, eps, kind, steps, restarts):
    a = eps/4; best_c, best_d = ci.clone(), di.clone(); best_l = torch.full((ci.shape[0],), -1e9, device=ci.device)
    for r in range(restarts):
        xc = (ci + torch.empty_like(ci).uniform_(-eps, eps)).clamp(0,1); xd = (di + torch.empty_like(di).uniform_(-eps, eps)).clamp(0,1)
        for _ in range(steps):
            xc.requires_grad_(True); xd.requires_grad_(True)
            with torch.backends.cudnn.flags(enabled=False):
                l = per_sample_loss(fwd(m, xc, xd, mo), y, kind)
                g_c, g_d = torch.autograd.grad(l.sum(), [xc, xd])
            with torch.no_grad():
                up = l > best_l; best_l = torch.where(up, l, best_l); best_c[up] = xc[up]; best_d[up] = xd[up]
                xc = torch.min(torch.max(xc + a*g_c.sign(), ci-eps), ci+eps).clamp(0,1).detach()
                xd = torch.min(torch.max(xd + a*g_d.sign(), di-eps), di+eps).clamp(0,1).detach()
        with torch.no_grad():
            l = per_sample_loss(fwd(m, xc, xd, mo), y, kind); up = l > best_l; best_c[up] = xc[up]; best_d[up] = xd[up]; best_l = torch.where(up, l, best_l)
    return best_c.detach(), best_d.detach()
def attack_chunk(m, a, b, eps, kind):
    A = []
    for i in range(a, b, BATCH):
        j = min(i+BATCH, b)
        xc, xd = pgd_run(m, CI[i:j].to(device), DI[i:j].to(device), MO[i:j].to(device), LB[i:j].to(device), eps, kind, STEPS, RESTARTS)
        with torch.no_grad(): A.append(fwd(m, xc, xd, MO[i:j].to(device)).cpu())
    return torch.cat(A).numpy()
def done_jobs():
    return {json.loads(l)['job'] for l in open(RES) if l.strip()} if os.path.exists(RES) else set()
def log(rec):
    with open(RES, 'a') as f: f.write(json.dumps(rec) + '\n')
done = done_jobs()
def out_of_time(): return (time.time()-T0)/60 > TIME_LIMIT_MIN

stopped = False
for name, m in models.items():
    clean = predict(m)
    for kind in KINDS:
        for ci_, (a, b) in enumerate(chunks):
            job = f'{name}_{kind}_{ci_}'
            if job in done: continue
            if out_of_time(): print('TIME LIMIT reached - run this cell again to resume.'); stopped = True; break
            t1 = time.time(); pa = attack_chunk(m, a, b, EPS_I/255, kind)
            np.savez_compressed(f'{OUT}/{job}.npz', adv=pa, clean=clean[a:b], y=Y[a:b])
            log({'job': job, 'model': name, 'kind': kind, 'chunk': ci_}); print(f'done {job} ({time.time()-t1:.0f}s)', flush=True)
        if stopped: break
    if stopped: break

# ================= analysis =================
def load_full(folder, name, kind):
    parts = [f'{folder}/{name}_{kind}_{c}.npz' for c in range(len(chunks))]
    if not all(os.path.exists(p) for p in parts): return None
    z = [np.load(p) for p in parts]
    return np.concatenate([q['y'] for q in z]), np.concatenate([q['clean'] for q in z]), np.concatenate([q['adv'] for q in z])
def get(folder, name):
    r = [load_full(folder, name, k) for k in KINDS]
    if any(x is None for x in r): return None
    assert np.array_equal(r[0][0], Y), f'{name}: label order differs from this run (different lesion selection)'
    return r[0][1], [x[2] for x in r]
def worst_drop(y, cl, advs): return max(macro_auroc(y, cl) - macro_auroc(y, a) for a in advs)
M = {'quantum_orig': get(STORE, 'quantum')}
for s in NEW_SEEDS: M[f'quantum_s{s}'] = get(OUT, f'qnew{s}')
for s in TWIN_SEEDS: M[f'twin_s{s}'] = get(STORE, f'twin{s}')
missing = [k for k, v in M.items() if v is None]
print(f'\n==== {n} lesions, eps={EPS_I}/255, worst of BCE/margin ====')
if missing: print('incomplete, missing:', missing, '-> run again to resume.')
else:
    names = list(M); qn = [k for k in names if k.startswith('quantum')]; tn = [k for k in names if k.startswith('twin')]
    drop = {k: worst_drop(Y, M[k][0], M[k][1]) for k in names}
    for k in names: print(f'{k:14s} clean AUROC {macro_auroc(Y, M[k][0]):.4f} | adversarial AUROC {macro_auroc(Y, M[k][0])-drop[k]:.4f} | drop {drop[k]:.4f}')
    dt = np.array([drop[k] for k in tn]); sd = dt.std(ddof=1)
    rng = np.random.default_rng(0); D = []
    for _ in range(BOOT_B):
        i = rng.integers(0, n, n)
        if (Y[i].sum(0) > 0).sum() < 3: continue
        D.append([worst_drop(Y[i], M[k][0][i], [a[i] for a in M[k][1]]) for k in names])
    D = np.array(D); col = {k: j for j, k in enumerate(names)}; Tm = D[:, [col[k] for k in tn]].mean(1)
    print(f'\ntwins: mean drop {dt.mean():.4f}, SD {sd:.4f}, range [{dt.min():.4f}, {dt.max():.4f}]')
    print('\n-- pre-specified rule H2, one test per quantum model (drop < twin mean - 2 SD AND bootstrap CI of the difference entirely below 0) --')
    for k in qn:
        diff = D[:, col[k]] - Tm; lo, hi = np.percentile(diff, [2.5, 97.5])
        print(f'{k:14s} drop {drop[k]:.4f} | diff vs twin mean {drop[k]-dt.mean():+.4f} [95% CI {lo:+.4f}, {hi:+.4f}] | advantage: {bool((drop[k] < dt.mean()-2*sd) and (hi < 0))}')
    print('\n-- joint comparison, all quantum models vs the 5 twins (added after the new seeds; reported as a robustness check) --')
    dq = np.array([drop[k] for k in qn]); Qm = D[:, [col[k] for k in qn]].mean(1); diff = Qm - Tm; lo, hi = np.percentile(diff, [2.5, 97.5])
    print(f'quantum models (n={len(qn)}): drops {np.round(dq,4).tolist()}, mean {dq.mean():.4f}, SD {dq.std(ddof=1):.4f}')
    print(f'mean quantum - mean twin: {dq.mean()-dt.mean():+.4f} [95% lesion-bootstrap CI {lo:+.4f}, {hi:+.4f}]')
    print('every quantum drop below every twin drop:', bool(dq.max() < dt.min()))
    allv = np.concatenate([dq, dt]); obs = dq.mean(); cnt_le = tot = 0
    for comb in itertools.combinations(range(len(allv)), len(dq)):
        tot += 1; cnt_le += int(allv[list(comb)].mean() <= obs + 1e-12)
    print(f'exact one-sided permutation test on model-level drops ({len(dq)} vs {len(dt)}): p = {cnt_le}/{tot} = {cnt_le/tot:.4f}')
    print('(model-level test: seeds are the unit; the lesion bootstrap above captures test-set sampling, not training-seed variation)')
    print('\nclean AUROC on the 500-lesion set: quantum', np.round([macro_auroc(Y, M[k][0]) for k in qn], 4).tolist(), '| twins', np.round([macro_auroc(Y, M[k][0]) for k in tn], 4).tolist())
if not stopped:
    import shutil; shutil.make_archive('/kaggle/working/step9_results', 'zip', OUT)
    print('zip MB:', round(os.path.getsize('/kaggle/working/step9_results.zip')/1e6, 1), '-> download from Output, upload as dataset, paste path.')
print('minutes used:', round((time.time()-T0)/60, 1))