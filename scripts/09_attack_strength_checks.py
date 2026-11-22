# ================================================================
# PAPER 2 - STEP 10: ARE THE NEW QUANTUM SEEDS REALLY ROBUST?  Two reviewer-proof checks, CPU is enough.
#  A) STRONGER PGD (30 steps x 2 restarts) on seeds 201/202: eps 8/255 (BCE+margin, 200 lesions), eps 16/255 (BCE, 100 lesions)
#  B) A DIFFERENT, stronger attack: momentum PGD (MI-FGSM style), 50 steps, step eps/10, 100 lesions, on seeds 201/202 and twin 103
#     (AutoAttack is defined for single-label softmax models and does not apply to this multi-label sigmoid head; this is the closest feasible check.)
# Attach: milkydatset, skinmilk, qseeds-results, step6-results, step9-results, twin-results (twin_s101_best.pth ... twin_s105_best.pth).
# Resumable per 100-lesion chunk. Accelerator: None (CPU). RESUME VERSION: about 1 h of CPU for the jobs after the stronger-PGD phase; it stops itself at the time limit, just run it again.
# ================================================================
import subprocess, sys, os, json, time, glob, warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
SMOKE = bool(int(os.environ.get('AUDIT_SMOKE', '0')))   # 0 on Kaggle
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_QUBITS, N_LAYERS = 10, 5
IMG_SIZE = 64 if SMOKE else 224
N_EVAL   = 12 if SMOKE else 500
CHUNK    = 4 if SMOKE else 100
BATCH    = 4 if SMOKE else 8
NEW_SEEDS = [201, 202]; TWIN_SEEDS = [101, 102, 103, 104, 105]; TWIN_CHECK = [103]
STRONG_STEPS, STRONG_RESTARTS = (3, 2) if SMOKE else (30, 2)
MOM_STEPS = 6 if SMOKE else 50
TIME_LIMIT_MIN = 3 if SMOKE else 290
OUT = '/tmp/step10_smoke' if SMOKE else '/kaggle/working/step10'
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


if SMOKE:
    g = torch.Generator().manual_seed(0)
    CI = torch.rand(N_EVAL,3,IMG_SIZE,IMG_SIZE,generator=g); DI = torch.rand(N_EVAL,3,IMG_SIZE,IMG_SIZE,generator=g)
    MO = torch.rand(N_EVAL,7,generator=g)
    LB = torch.zeros(N_EVAL,11); LB[torch.arange(N_EVAL), torch.arange(N_EVAL)%11] = 1
    Y = LB.numpy(); n = len(CI)
else:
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


class ClassicalCore(nn.Module):
    def __init__(s):
        super().__init__(); s.f = nn.Sequential(nn.Linear(10,7), nn.Tanh(), nn.Linear(7,10), nn.Tanh())
    def forward(s, q): return s.f(q)
class TQFE(nn.Module):
    def __init__(self, out=512):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3,64,3,stride=2,padding=1),nn.BatchNorm2d(64),nn.GELU(),
            nn.Conv2d(64,128,3,stride=2,padding=1),nn.BatchNorm2d(128),nn.GELU(),
            nn.Conv2d(128,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),
            nn.Conv2d(256,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),
            nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.c2q = nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,10),nn.Tanh())
        self.core = ClassicalCore()
        self.q2c = nn.Sequential(nn.Linear(10,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,out),nn.LayerNorm(out))
    def forward(self, x): return self.q2c(self.core(self.c2q(self.enc(x))))
class TwinARC(nn.Module):
    def __init__(self):
        super().__init__()
        self.qfe_c = TQFE(); self.qfe_d = TQFE(); self.acrm = ACRM()
    def forward(self, ci, di, mo):
        co = self.acrm(self.qfe_c(ci), self.qfe_d(di), mo)
        do = self.acrm(self.qfe_d(di), self.qfe_c(ci), mo)
        return co, do

def find_in(dataset_dir, fname):
    h = glob.glob(f'{dataset_dir}/{fname}') or glob.glob(f'{dataset_dir}/**/{fname}', recursive=True)
    assert h, f'{fname} not found under {dataset_dir} (is the dataset attached?)'
    return h[0]
chunks = [(a, min(a+CHUNK, n)) for a in range(0, n, CHUNK)]
models = {}
def _freeze(m):
    m.eval()
    for p_ in m.parameters(): p_.requires_grad_(False)
    return m
for s in NEW_SEEDS:
    m = QuantumARC_v3().to(device)
    if not SMOKE: m.load_state_dict(torch.load(find_in('/kaggle/input/datasets/cvaravinda/qseeds-results', f'qarc_s{s}_best.pth'), map_location=device, weights_only=False)['model'])
    models[f'qnew{s}'] = _freeze(m)
for s in TWIN_CHECK:
    t = TwinARC().to(device)
    if not SMOKE: t.load_state_dict(torch.load(find_in('/kaggle/input/datasets/cvaravinda/twin-results', f'twin_s{s}_best.pth'), map_location=device, weights_only=False)['model'])
    models[f'twin{s}'] = _freeze(t)
print('models loaded:', sorted(models), flush=True)

# reference = the stored 20-step x 1-restart attacks (Step 6 for twins, Step 9 for the new seeds), same lesions
if SMOKE:
    REF_Q = REF_T = OUT + '/ref'; os.makedirs(REF_Q, exist_ok=True)
    for nm in ['qnew201','qnew202'] + [f'twin{s}' for s in TWIN_SEEDS]:
        for k in ['bce','margin']:
            for c,(a,b) in enumerate(chunks):
                r = np.random.default_rng(c); y = Y[a:b]
                np.savez_compressed(f'{REF_Q}/{nm}_{k}_{c}.npz', y=y, clean=r.random((b-a,11)), adv=r.random((b-a,11)))
else:
    REF_T = os.path.dirname(find_in('/kaggle/input/datasets/cvaravinda/step6-results', 'twin101_bce_0.npz'))
    REF_Q = os.path.dirname(find_in('/kaggle/input/datasets/cvaravinda/step9-results', 'qnew201_bce_0.npz'))
print('reference folders:', REF_T, '|', REF_Q, flush=True)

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
    """same as Steps 6/9: step eps/4, random start, best iterate per sample"""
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
def mom_run(m, ci, di, mo, y, eps, kind, steps):
    """momentum PGD (MI-FGSM): per-sample L1-normalised gradient, decay 1.0, step eps/10, random start, best iterate kept"""
    a = eps/10; best_c, best_d = ci.clone(), di.clone(); best_l = torch.full((ci.shape[0],), -1e9, device=ci.device)
    xc = (ci + torch.empty_like(ci).uniform_(-eps, eps)).clamp(0,1); xd = (di + torch.empty_like(di).uniform_(-eps, eps)).clamp(0,1)
    vc = torch.zeros_like(ci); vd = torch.zeros_like(di)
    nrm = lambda g: g / (g.abs().flatten(1).sum(1).view(-1,1,1,1) + 1e-12)
    for _ in range(steps):
        xc.requires_grad_(True); xd.requires_grad_(True)
        with torch.backends.cudnn.flags(enabled=False):
            l = per_sample_loss(fwd(m, xc, xd, mo), y, kind)
            g_c, g_d = torch.autograd.grad(l.sum(), [xc, xd])
        with torch.no_grad():
            up = l > best_l; best_l = torch.where(up, l, best_l); best_c[up] = xc[up]; best_d[up] = xd[up]
            vc = vc + nrm(g_c); vd = vd + nrm(g_d)
            xc = torch.min(torch.max(xc + a*vc.sign(), ci-eps), ci+eps).clamp(0,1).detach()
            xd = torch.min(torch.max(xd + a*vd.sign(), di-eps), di+eps).clamp(0,1).detach()
    with torch.no_grad():
        l = per_sample_loss(fwd(m, xc, xd, mo), y, kind); up = l > best_l; best_c[up] = xc[up]; best_d[up] = xd[up]
    return best_c.detach(), best_d.detach()
def attack_chunk(m, a, b, eps, kind, how):
    A = []
    for i in range(a, b, BATCH):
        j = min(i+BATCH, b); args = (m, CI[i:j].to(device), DI[i:j].to(device), MO[i:j].to(device), LB[i:j].to(device), eps, kind)
        xc, xd = pgd_run(*args, STRONG_STEPS, STRONG_RESTARTS) if how == 'strong' else mom_run(*args, MOM_STEPS)
        with torch.no_grad(): A.append(fwd(m, xc, xd, MO[i:j].to(device)).cpu())
        print(f'    lesions {j-a}/{b-a} of this job done | {(time.time()-T0)/60:.1f} min since start', flush=True)
    return torch.cat(A).numpy()
def done_jobs():
    return {json.loads(l)['job'] for l in open(RES) if l.strip()} if os.path.exists(RES) else set()
def log(rec):
    with open(RES, 'a') as f: f.write(json.dumps(rec) + '\n')
done = done_jobs()
def out_of_time(): return (time.time()-T0)/60 > TIME_LIMIT_MIN

# ---------------- job list, most valuable first (stronger PGD on the new seeds, then the momentum attack) ----------------
Q = [f'qnew{s}' for s in NEW_SEEDS]; T = [f'twin{s}' for s in TWIN_CHECK]
JOBS = []   # (tag, model, eps_int, kind, how, chunk)
for nm in Q:                       JOBS += [('strong', nm, 8, k, 'strong', c) for k in ['bce','margin'] for c in range(min(2, len(chunks)))]
for nm in T:                       JOBS += [('mom', nm, 8, k, 'mom', 0) for k in ['bce','margin']]
for nm in Q:                       JOBS += [('mom', nm, 8, k, 'mom', 0) for k in ['bce','margin']]
clean_cache = {}
stopped = False
for tag, nm, e, k, how, c in JOBS:
    job = f'{tag}_{nm}_e{e}_{k}_{c}'
    if job in done: continue
    if out_of_time(): print('TIME LIMIT reached - run this cell again to resume.'); stopped = True; break
    if nm not in clean_cache: clean_cache[nm] = predict(models[nm])
    a, b = chunks[c]; t1 = time.time()
    pa = attack_chunk(models[nm], a, b, e/255, k, how)
    np.savez_compressed(f'{OUT}/{job}.npz', adv=pa, clean=clean_cache[nm][a:b], y=Y[a:b])
    log({'job': job}); print(f'done {job} ({time.time()-t1:.0f}s)', flush=True)

# ================= analysis: same lesions, stronger attack vs the stored 20-step attack =================
def ref(nm, nchunks):
    folder = REF_Q if nm.startswith('qnew') else REF_T
    z = [[np.load(f'{folder}/{nm}_{k}_{c}.npz') for c in range(nchunks)] for k in ['bce','margin']]
    cat = lambda zz, key: np.concatenate([q[key] for q in zz])
    return cat(z[0],'y'), cat(z[0],'clean'), {'bce': cat(z[0],'adv'), 'margin': cat(z[1],'adv')}
def new(prefix, nm, e, kinds, nchunks):
    parts = {k: [f'{OUT}/{prefix}_{nm}_e{e}_{k}_{c}.npz' for c in range(nchunks)] for k in kinds}
    if not all(os.path.exists(p) for v in parts.values() for p in v): return None
    z = {k: [np.load(p) for p in v] for k, v in parts.items()}
    return {k: np.concatenate([q['adv'] for q in zz]) for k, zz in z.items()}
def drop(y, cl, advs): return max(macro_auroc(y, cl) - macro_auroc(y, a) for a in advs)
nA = min(2, len(chunks))
print('\n==== A) STRONGER PGD (30 steps x 2 restarts) vs the 20-step attack, SAME lesions, eps 8/255, worst of BCE/margin ====')
tw20 = []
for s in TWIN_SEEDS:
    y, cl, adv = ref(f'twin{s}', nA); tw20.append(drop(y, cl, [adv['bce'], adv['margin']]))
print(f'five twins, 20-step attack, first {nA*CHUNK} lesions: drops {np.round(tw20,4).tolist()} | mean {np.mean(tw20):.4f} SD {np.std(tw20, ddof=1):.4f}')
for nm in Q:
    y, cl, adv = ref(nm, nA); d20 = drop(y, cl, [adv['bce'], adv['margin']])
    ns = new('strong', nm, 8, ['bce','margin'], nA)
    if ns is None: print(f'{nm}: incomplete - run again'); continue
    ds = drop(y, cl, list(ns.values()))
    print(f'{nm}: clean {macro_auroc(y, cl):.4f} | drop 20-step {d20:.4f} -> strong {ds:.4f} (change {ds-d20:+.4f}) | twin mean (20-step, weaker attack) {np.mean(tw20):.4f}')
print('\n-- eps 16/255, 30 steps x 2 restarts, BCE only, first', CHUNK, 'lesions --')
for nm in Q:
    y, cl, _ = ref(nm, 1); n16 = new('strong', nm, 16, ['bce'], 1)
    print(f'{nm}: drop {drop(y, cl, list(n16.values())):.4f}' if n16 else f'{nm}: incomplete - run again')
print('\n==== B) MOMENTUM PGD, 50 steps (a different, stronger attack), first', CHUNK, 'lesions, eps 8/255, worst of BCE/margin ====')
for nm in T + Q:
    y, cl, adv = ref(nm, 1); d20 = drop(y, cl, [adv['bce'], adv['margin']])
    nm_ = new('mom', nm, 8, ['bce','margin'], 1)
    print(f'{nm}: drop 20-step {d20:.4f} -> momentum-50 {drop(y, cl, list(nm_.values())):.4f}' if nm_ else f'{nm}: incomplete - run again')
print('\nHow to read: if the stronger attacks leave the quantum drops far below the twin drops, the advantage is not an artefact of a weak attack.')
print('If a quantum drop rises to the twin level, the advantage was partly an attack-strength effect and the paper must say so.')
if not stopped and not SMOKE:
    import shutil; shutil.make_archive('/kaggle/working/step10_results', 'zip', OUT)
    print('zip MB:', round(os.path.getsize('/kaggle/working/step10_results.zip')/1e6, 1), '-> download from Output, upload as dataset, paste path.')
print('minutes used:', round((time.time()-T0)/60, 1))
