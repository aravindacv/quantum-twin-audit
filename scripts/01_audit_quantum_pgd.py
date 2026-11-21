# ================================================================
# PAPER 2 - STEP 2: CORRECTED ROBUSTNESS AUDIT (resumable)
# Needs: GPU (T4), the same Kaggle inputs/model as Blocks 1-4.
# Writes: /kaggle/working/audit2/results.jsonl + per-job .npz files
# ================================================================
import subprocess, sys, os, json, time, copy, warnings
warnings.filterwarnings('ignore')
SMOKE = bool(int(os.environ.get('AUDIT_SMOKE', '0')))   # 0 on Kaggle
if not SMOKE:
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'pennylane',
                    'pennylane-lightning', '--quiet'], capture_output=True)
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_QUBITS, N_LAYERS = 10, 5
IMG_SIZE = 64 if SMOKE else 224
N_EVAL   = 12 if SMOKE else 200          # same 200 lesions as the paper
BATCH    = 4 if SMOKE else 8
EPS_PIX  = [2/255, 4/255, 8/255]         # L_inf in [0,1] pixel space
STEPS    = 3 if SMOKE else 20
ATTACKS  = ['bce', 'margin']             # worst case of the two is reported
PROBE_DELTA = 2/255                      # PDIS probe magnitude
TIME_LIMIT_MIN = 170
BOOT_B   = 200 if SMOKE else 1000
OUT = '/tmp/audit2_smoke' if SMOKE else '/kaggle/working/audit2'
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

# ---------------- model (identical to the trained architecture) ----
if SMOKE:
    def quantum_circuit(inputs, weights):
        return [torch.cos(inputs[i]*np.pi + weights[:, i, :].sum()) for i in range(N_QUBITS)]
else:
    import pennylane as qml
    dev_qml = qml.device('lightning.qubit', wires=N_QUBITS)
    @qml.qnode(dev_qml, interface='torch', diff_method='adjoint')
    def quantum_circuit(inputs, weights):
        for i in range(N_QUBITS):
            qml.RY(inputs[i]*np.pi, wires=i)
        for layer in range(N_LAYERS):
            for i in range(N_QUBITS):
                qml.RX(weights[layer,i,0], wires=i)
                qml.RY(weights[layer,i,1], wires=i)
                qml.RZ(weights[layer,i,2], wires=i)
            for i in range(N_QUBITS):
                qml.CNOT(wires=[i,(i+1)%N_QUBITS])
            for i in range(0,N_QUBITS-2,2):
                qml.CNOT(wires=[i,i+2])
            for i in range(N_QUBITS//2):
                qml.CZ(wires=[i,i+N_QUBITS//2])
        for i in range(N_QUBITS):
            qml.Hadamard(wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

class QFE(nn.Module):
    def __init__(self, out=512):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3,64,3,stride=2,padding=1),nn.BatchNorm2d(64),nn.GELU(),
            nn.Conv2d(64,128,3,stride=2,padding=1),nn.BatchNorm2d(128),nn.GELU(),
            nn.Conv2d(128,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),
            nn.Conv2d(256,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),
            nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.c2q = nn.Sequential(nn.Linear(256,128),nn.GELU(),
                                 nn.Linear(128,N_QUBITS),nn.Tanh())
        self.qw  = nn.Parameter(torch.randn(N_LAYERS,N_QUBITS,3)*0.1)
        self.q2c = nn.Sequential(nn.Linear(N_QUBITS,256),nn.GELU(),nn.Dropout(0.1),
                                 nn.Linear(256,out),nn.LayerNorm(out))
    def forward(self, x):
        B = x.shape[0]; qi = self.c2q(self.enc(x))
        qo = [torch.stack(quantum_circuit(qi[i], self.qw)) for i in range(B)]
        return self.q2c(torch.stack(qo).to(device=x.device, dtype=x.dtype))   # PennyLane may return CPU/float64

class ACRM(nn.Module):
    def __init__(self, fd=512, nc=7, cd=256, ncls=11, do=0.2):
        super().__init__()
        self.nc = nc
        self.proj = nn.Sequential(nn.Linear(fd,cd*2),nn.GELU(),nn.Dropout(do),
                                  nn.Linear(cd*2,cd),nn.LayerNorm(cd))
        self.menc = nn.Sequential(nn.Linear(nc,cd),nn.GELU(),nn.Linear(cd,cd),nn.LayerNorm(cd))
        self.gates = nn.ModuleList([nn.Sequential(nn.Linear(cd*2,cd),nn.GELU(),
                     nn.Linear(cd,cd),nn.Sigmoid()) for _ in range(nc)])
        self.gru = nn.GRU(cd,cd,num_layers=2,batch_first=True,dropout=do)
        self.attn = nn.MultiheadAttention(cd,8,dropout=do,batch_first=True)
        self.cscorer = nn.Linear(cd,1)
        self.diaghead = nn.Sequential(nn.Linear(cd*2,cd),nn.GELU(),nn.Dropout(do),
                                      nn.Linear(cd,ncls),nn.Sigmoid())
        self.archead = nn.Sequential(nn.Linear(cd,64),nn.GELU(),nn.Linear(64,1),nn.Sigmoid())
    def forward(self, cf, df, mo):
        cp = self.proj(cf); dp = self.proj(df); me = self.menc(mo)
        gated = [self.gates[i](torch.cat([cp, me*mo[:,i:i+1]], dim=-1))*me for i in range(self.nc)]
        out, h = self.gru(torch.stack(gated, dim=1)); final = h[-1]
        fused,_ = self.attn(cp.unsqueeze(1), dp.unsqueeze(1), dp.unsqueeze(1))
        act = torch.softmax(self.cscorer(out).squeeze(-1), dim=-1)
        comb = torch.cat([final, fused.squeeze(1)], dim=-1)
        return {'diagnosis': self.diaghead(comb), 'concept_activations': act,
                'arc_score': self.archead(final)}

class QuantumARC_v3(nn.Module):
    def __init__(self):
        super().__init__()
        self.qfe_c = QFE(); self.qfe_d = QFE(); self.acrm = ACRM()
    def forward(self, ci, di, mo):
        co = self.acrm(self.qfe_c(ci), self.qfe_d(di), mo)
        do = self.acrm(self.qfe_d(di), self.qfe_c(ci), mo)
        return co, do

model = QuantumARC_v3().to(device)
if not SMOKE:
    MODEL_DIR = '/kaggle/input/models/cvaravinda/quantum-arc-v3-best/pytorch/default/1'
    ckpt = torch.load(f'{MODEL_DIR}/QUANTUM_ARC_v3_COMPLETE.pth', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
model.eval()
for p_ in model.parameters(): p_.requires_grad_(False)   # attack gradients only wrt the input

def fwd(m, ci, di, mo):
    """ci, di are PIXEL-space [0,1]; normalisation happens here. Always eval mode."""
    return m((ci-MEAN)/STD, (di-MEAN)/STD, mo)[0]['diagnosis']

# ---------------- data (same split / same first-200 lesions as before) ----
if SMOKE:
    g = torch.Generator().manual_seed(0)
    CI = torch.rand(N_EVAL,3,IMG_SIZE,IMG_SIZE,generator=g)
    DI = torch.rand(N_EVAL,3,IMG_SIZE,IMG_SIZE,generator=g)
    MO = torch.rand(N_EVAL,7,generator=g)
    LB = torch.zeros(N_EVAL,11); LB[torch.arange(N_EVAL), torch.arange(N_EVAL)%11] = 1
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
    sub = val_split[val_split['lesion_id'].isin(val_split['lesion_id'].unique()[:N_EVAL])]
    def load_img(path):
        try:
            im = Image.open(path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
            return torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/255.
        except Exception:
            return torch.zeros(3, IMG_SIZE, IMG_SIZE)
    CI=[];DI=[];MO=[];LB=[]
    for lid, d in sub.groupby('lesion_id', sort=False):
        cl = d[d['image_type']=='clinical: close-up']; dm = d[d['image_type']=='dermoscopic']
        CI.append(load_img(cl['image_path'].values[0]) if len(cl) else torch.zeros(3,IMG_SIZE,IMG_SIZE))
        DI.append(load_img(dm['image_path'].values[0]) if len(dm) else torch.zeros(3,IMG_SIZE,IMG_SIZE))
        MO.append(torch.tensor(d[MONET_FEATURES].mean().values.astype(np.float32)))
        LB.append(torch.tensor(d[CLASSES].iloc[0].values.astype(np.float32)))
    CI=torch.stack(CI); DI=torch.stack(DI); MO=torch.stack(MO); LB=torch.stack(LB)
print(f'data: {len(CI)} lesions | classes present: {int((LB.sum(0)>0).sum())}/11')

def macro_auroc(y, p):
    a = [roc_auc_score(y[:,c], p[:,c]) for c in range(y.shape[1])
         if y[:,c].sum() > 0 and (1-y[:,c]).sum() > 0]
    return float(np.mean(a)) if a else float('nan')

def batches():
    for i in range(0, len(CI), BATCH):
        s = slice(i, i+BATCH)
        yield CI[s].to(device), DI[s].to(device), MO[s].to(device), LB[s].to(device)

@torch.no_grad()
def predict(m, ci_all=None, di_all=None, mo_all=None):
    out = []
    for i in range(0, len(CI), BATCH):
        s = slice(i, i+BATCH)
        c = (CI if ci_all is None else ci_all)[s].to(device)
        d = (DI if di_all is None else di_all)[s].to(device)
        o = (MO if mo_all is None else mo_all)[s].to(device)
        out.append(fwd(m, c, d, o).cpu())
    return torch.cat(out).numpy()

def per_sample_loss(p, y, kind):
    p = p.clamp(1e-6, 1-1e-6); z = torch.log(p/(1-p))        # logits recovered from sigmoid head
    if kind == 'bce':
        return F.binary_cross_entropy_with_logits(z, y, reduction='none').sum(1)
    t = y.argmax(1)
    zt = z.gather(1, t[:,None]).squeeze(1)
    zo = z.masked_fill(F.one_hot(t, z.shape[1]).bool(), -1e9).max(1).values
    return zo - zt

def pgd(m, ci, di, mo, y, eps, kind):
    """L_inf PGD in pixel space, model in eval mode, per-sample worst iterate kept."""
    a = eps/4
    xc = (ci + torch.empty_like(ci).uniform_(-eps, eps)).clamp(0,1)
    xd = (di + torch.empty_like(di).uniform_(-eps, eps)).clamp(0,1)
    best_c, best_d = xc.clone(), xd.clone()
    best_l = torch.full((ci.shape[0],), -1e9, device=ci.device)
    for _ in range(STEPS):
        xc.requires_grad_(True); xd.requires_grad_(True)
        with torch.backends.cudnn.flags(enabled=False):   # cuDNN GRU backward needs train mode; this keeps eval mode
            l = per_sample_loss(fwd(m, xc, xd, mo), y, kind)
            g_c, g_d = torch.autograd.grad(l.sum(), [xc, xd])
        with torch.no_grad():
            up = l > best_l
            best_l = torch.where(up, l, best_l)
            best_c[up] = xc[up]; best_d[up] = xd[up]
            xc = torch.min(torch.max(xc + a*g_c.sign(), ci-eps), ci+eps).clamp(0,1).detach()
            xd = torch.min(torch.max(xd + a*g_d.sign(), di-eps), di+eps).clamp(0,1).detach()
    with torch.no_grad():                                      # score the final iterate too
        l = per_sample_loss(fwd(m, xc, xd, mo), y, kind); up = l > best_l
        best_c[up] = xc[up]; best_d[up] = xd[up]
    return best_c.detach(), best_d.detach()

def tv_pdis(p, q):             # paper's PDIS definition (bounded below by 1-2/11)
    return 1 - np.abs(p-q).mean(1)
def pdis_tv(p, q):             # normalised total-variation version, spans [0,1]
    p = p/p.sum(1,keepdims=True); q = q/q.sum(1,keepdims=True)
    return 1 - 0.5*np.abs(p-q).sum(1)

def done_jobs():
    if not os.path.exists(RES): return set()
    return {json.loads(l)['job'] for l in open(RES) if l.strip()}
def log(rec):
    with open(RES, 'a') as f: f.write(json.dumps(rec) + '\n')
def out_of_time():
    return (time.time()-T0)/60 > TIME_LIMIT_MIN

done = done_jobs()
Y = LB.numpy()

# ---- JOB 0: determinism + BN-drift diagnosis of the OLD protocol ----
if 'diag' not in done:
    p1 = predict(model); p2 = predict(model)
    a_clean = macro_auroc(Y, p1)
    legacy = copy.deepcopy(model)                       # reproduce the old FGSM loop (train mode)
    for p_ in legacy.parameters(): p_.requires_grad_(True)
    for ci, di, mo, y in batches():
        ci_a = ci.clone().requires_grad_(True); di_a = di.clone().requires_grad_(True)
        legacy.train()
        pr = fwd(legacy, ci_a, di_a, mo)
        F.cross_entropy(pr, y.argmax(1)).backward()
        legacy.eval()
    a_after = macro_auroc(Y, predict(legacy))
    # MONET side-channel: how much of the signal is unattacked metadata?
    a_mo0 = macro_auroc(Y, predict(model, mo_all=torch.zeros_like(MO)))
    perm = torch.randperm(len(MO), generator=torch.Generator().manual_seed(0))
    a_mosh = macro_auroc(Y, predict(model, mo_all=MO[perm]))
    log({'job': 'diag', 'eval_deterministic': bool(np.allclose(p1, p2, atol=1e-6)),
         'clean_auroc': a_clean, 'clean_auroc_after_legacy_train_mode_loop': a_after,
         'clean_auroc_monet_zeroed': a_mo0, 'clean_auroc_monet_shuffled': a_mosh})
    print('diag ->', open(RES).read().splitlines()[-1][:300])

# ---- JOBS: corrected PGD per (eps, loss) ----
p_clean = predict(model)
for eps in EPS_PIX:
    for kind in ATTACKS:
        job = f'pgd_{kind}_{round(eps*255)}'
        if job in done: continue
        if out_of_time():
            print('TIME LIMIT reached - run this cell again to resume.'); break
        advp, advprobe = [], []
        cl_probe = []
        for ci, di, mo, y in batches():
            xc, xd = pgd(model, ci, di, mo, y, eps, kind)
            with torch.no_grad():
                advp.append(fwd(model, xc, xd, mo).cpu())
                nz = lambda t: (t + torch.empty_like(t).uniform_(-PROBE_DELTA, PROBE_DELTA)).clamp(0,1)
                advprobe.append(fwd(model, nz(xc), nz(xd), mo).cpu())
                cl_probe.append(fwd(model, nz(ci), nz(di), mo).cpu())
        pa = torch.cat(advp).numpy(); pap = torch.cat(advprobe).numpy(); pcp = torch.cat(cl_probe).numpy()
        np.savez_compressed(f'{OUT}/{job}.npz', y=Y, clean=p_clean, adv=pa, adv_probe=pap, clean_probe=pcp)
        flips = float((p_clean.argmax(1) != pa.argmax(1)).mean())
        acc_c = float((p_clean.argmax(1) == Y.argmax(1)).mean()); acc_a = float((pa.argmax(1) == Y.argmax(1)).mean())
        # detector: can PDIS (probe on the INPUT ONLY, no clean reference) separate clean from adversarial?
        yy = np.r_[np.zeros(len(pcp)), np.ones(len(pap))]
        det = {}
        for nm, fn in (('pdis_paper', tv_pdis), ('pdis_tv', pdis_tv)):
            sc = np.r_[-fn(p_clean, pcp), -fn(pa, pap)]
            det[nm + '_det_auroc'] = float(roc_auc_score(yy, sc))
        log({'job': job, 'eps_pix': eps, 'eps_255': round(eps*255), 'attack': kind,
             'clean_auroc': macro_auroc(Y, p_clean), 'adv_auroc': macro_auroc(Y, pa),
             'flip_rate': flips, 'top1_clean': acc_c, 'top1_adv': acc_a,
             'pdis_paper_min_possible': 1-2/11, **det})
        print(job, '->', open(RES).read().splitlines()[-1][:260])

# ---- SUMMARY: worst case over attacks + lesion-level bootstrap CI ----
rows = [json.loads(l) for l in open(RES) if l.strip()]
rng = np.random.default_rng(0)
print('\n==== SUMMARY (worst of BCE/margin; 95% lesion-bootstrap CI of AUROC drop) ====')
summ = []
for e in sorted({r['eps_255'] for r in rows if 'eps_255' in r}):
    npz = {k: np.load(f'{OUT}/pgd_{k}_{e}.npz') for k in ATTACKS if os.path.exists(f'{OUT}/pgd_{k}_{e}.npz')}
    if not npz: continue
    y = next(iter(npz.values()))['y']; cl = next(iter(npz.values()))['clean']
    drops = []
    for _ in range(BOOT_B):
        idx = rng.integers(0, len(y), len(y))
        if (y[idx].sum(0) > 0).sum() < 3: continue
        c = macro_auroc(y[idx], cl[idx])
        drops.append(max(c - macro_auroc(y[idx], v['adv'][idx]) for v in npz.values()))
    worst = max(macro_auroc(y, cl) - macro_auroc(y, v['adv']) for v in npz.values())
    lo, hi = np.percentile(drops, [2.5, 97.5])
    summ.append({'eps_255': e, 'worst_drop': worst, 'ci_lo': float(lo), 'ci_hi': float(hi)})
    print(f'eps={e}/255  worst-case AUROC drop {worst:.4f}  [95% CI {lo:.4f}, {hi:.4f}]')
log({'job': 'summary', 'rows': summ})
import shutil
if not SMOKE:
    shutil.make_archive('/kaggle/working/audit2_results', 'zip', OUT)
    print('\nzip size MB:', round(os.path.getsize('/kaggle/working/audit2_results.zip')/1e6, 2),
          '| result lines:', sum(1 for _ in open(RES)))
    print('Download /kaggle/working/audit2_results.zip, upload as a Kaggle dataset, paste me the dataset path.')
print('minutes used:', round((time.time()-T0)/60, 1))
