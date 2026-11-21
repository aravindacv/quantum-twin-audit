# ================================================================
# PAPER 2 - STEP 5: IS THE QUANTUM 'ROBUSTNESS' REAL? (image-reliance + gradient-masking checks, resumable)
# Needs: GPU (T4), the same Kaggle inputs/model as Blocks 1-4.
# Needs also: twin-results dataset (twin_s*_best.pth). Writes /kaggle/working/step5/results.jsonl
# ================================================================
import subprocess, sys, os, json, time, copy, warnings
warnings.filterwarnings('ignore')
SMOKE = bool(int(os.environ.get('AUDIT_SMOKE', '0')))   # 0 on Kaggle
if not SMOKE:
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'pennylane',
                    'pennylane-lightning', '--quiet'], capture_output=True)
import numpy as np, glob
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_QUBITS, N_LAYERS = 10, 5
IMG_SIZE = 64 if SMOKE else 224
N_EVAL   = 12 if SMOKE else 200          # same 200 lesions as the paper
BATCH    = 4 if SMOKE else 8
EPS_PIX  = [2/255, 4/255, 8/255]         # L_inf in [0,1] pixel space
STEPS    = 3 if SMOKE else 30
RESTARTS = 2 if SMOKE else 2
SEEDS    = [101,102] if SMOKE else [101,102,103,104,105]
ATTACKS  = ['bce', 'margin']             # worst case of the two is reported
PROBE_DELTA = 2/255                      # PDIS probe magnitude
TIME_LIMIT_MIN = 170
BOOT_B   = 200 if SMOKE else 1000
OUT = '/tmp/step5_smoke' if SMOKE else '/kaggle/working/step5'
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

# ---------------- twin model (same as Step 3/4) ----------------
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
if SMOKE: TWIN_DIR = '/tmp/twin_smoke'
else:
    h = glob.glob('/kaggle/working/twin/twin_s101_best.pth') or glob.glob('/kaggle/input/**/twin_s101_best.pth', recursive=True)
    TWIN_DIR = os.path.dirname(h[0]) if h else '/kaggle/working/twin'
twins = {}
for s in SEEDS:
    ck = f'{TWIN_DIR}/twin_s{s}_best.pth'
    if os.path.exists(ck):
        t = TwinARC().to(device); t.load_state_dict(torch.load(ck, map_location=device, weights_only=False)['model']); t.eval()
        for p_ in t.parameters(): p_.requires_grad_(False)
        twins[s] = t
print('twins loaded:', sorted(twins))

Y = LB.numpy()
def macro_auroc(y, p):
    a = [roc_auc_score(y[:,c], p[:,c]) for c in range(y.shape[1]) if y[:,c].sum() > 0 and (1-y[:,c]).sum() > 0]
    return float(np.mean(a)) if a else float('nan')
@torch.no_grad()
def predict(m, ci_all=None, di_all=None, mo_all=None):
    out = []
    for i in range(0, len(CI), BATCH):
        s = slice(i, i+BATCH)
        c = (CI if ci_all is None else ci_all)[s].to(device); d = (DI if di_all is None else di_all)[s].to(device)
        o = (MO if mo_all is None else mo_all)[s].to(device)
        out.append(fwd(m, c, d, o).cpu())
    return torch.cat(out).numpy()
def per_sample_loss(p, y, kind):
    p = p.clamp(1e-6, 1-1e-6); z = torch.log(p/(1-p))
    if kind == 'bce': return F.binary_cross_entropy_with_logits(z, y, reduction='none').sum(1)
    t = y.argmax(1); zt = z.gather(1, t[:,None]).squeeze(1)
    zo = z.masked_fill(F.one_hot(t, z.shape[1]).bool(), -1e9).max(1).values
    return zo - zt
def pgd_run(m, ci, di, mo, y, eps, kind, steps, restarts):
    """returns adversarial images; keeps the best (highest loss) over restarts AND steps, per sample."""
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
def attack_all(m, eps, kind, steps, restarts):
    A, B = [], []
    for i in range(0, len(CI), BATCH):
        s = slice(i, i+BATCH)
        xc, xd = pgd_run(m, CI[s].to(device), DI[s].to(device), MO[s].to(device), LB[s].to(device), eps, kind, steps, restarts)
        A.append(xc.cpu()); B.append(xd.cpu())
    return torch.cat(A), torch.cat(B)

def done_jobs():
    return {json.loads(l)['job'] for l in open(RES) if l.strip()} if os.path.exists(RES) else set()
def log(rec):
    with open(RES, 'a') as f: f.write(json.dumps(rec) + '\n')
done = done_jobs()
def out_of_time(): return (time.time()-T0)/60 > TIME_LIMIT_MIN

# ===== CHECK 1: how much does each model use the IMAGES? (forward only, fast) =====
gray = torch.full_like(CI, 0.5); mo_mean = MO.mean(0, keepdim=True).expand_as(MO).contiguous()
allm = {'quantum': model, **{f'twin{s}': t for s, t in twins.items()}}
print('\n==== CHECK 1: macro AUROC when information is removed ====')
print(f'{"model":9s} {"clean":>7s} {"images gray":>12s} {"MONET const":>12s}   (images gray = MONET-only; MONET const = images-only)')
c1 = {}
for name, m in allm.items():
    if f'c1_{name}' in done: continue
    r = {'job': f'c1_{name}', 'model': name, 'clean': macro_auroc(Y, predict(m)),
         'images_gray': macro_auroc(Y, predict(m, gray, gray)), 'monet_const': macro_auroc(Y, predict(m, None, None, mo_mean))}
    log(r)
for l in open(RES):
    r = json.loads(l)
    if r['job'].startswith('c1_'): print(f'{r["model"]:9s} {r["clean"]:7.4f} {r["images_gray"]:12.4f} {r["monet_const"]:12.4f}'); c1[r['model']] = r

# ===== CHECK 2: gradient-masking test on the QUANTUM model: much stronger attack =====
# (a) 50 steps x 3 restarts at 8/255 and 16/255, BCE; (b) transfer: twin-made adversarial images shown to the quantum model
print('\n==== CHECK 2a: stronger direct attack on the quantum model (macro AUROC after attack) ====')
qclean = predict(model); qauc = macro_auroc(Y, qclean)
for eps_i in [8, 16]:
    job = f'c2a_q_bce_{eps_i}'
    if job in done or out_of_time(): continue
    xc, xd = attack_all(model, eps_i/255, 'bce', STEPS, RESTARTS)
    pa = predict(model, xc, xd); np.savez_compressed(f'{OUT}/{job}.npz', y=Y, clean=qclean, adv=pa)
    log({'job': job, 'eps_255': eps_i, 'steps': STEPS, 'restarts': RESTARTS, 'clean': qauc, 'adv': macro_auroc(Y, pa), 'drop': qauc - macro_auroc(Y, pa)})
    print('done', job, flush=True)
for l in open(RES):
    r = json.loads(l)
    if r['job'].startswith('c2a_'): print(f'quantum eps={r["eps_255"]}/255  {r["steps"]} steps x {r["restarts"]} restarts: clean {r["clean"]:.4f} -> adv {r["adv"]:.4f}  (drop {r["drop"]:.4f})')
print('reference (Step 2, 20 steps x 1): eps=8 drop 0.0579')

print('\n==== CHECK 2b: TRANSFER attack, twin-made images (20 steps, 8/255, BCE) shown to the quantum model ====')
for s, t in twins.items():
    job = f'c2b_twin{s}'
    if job in done or out_of_time(): continue
    xc, xd = attack_all(t, 8/255, 'bce', 20, 1)
    pt = predict(t, xc, xd); pq = predict(model, xc, xd)
    tc = predict(t)
    log({'job': job, 'seed': s, 'twin_clean': macro_auroc(Y, tc), 'twin_on_own_adv': macro_auroc(Y, pt),
         'quantum_clean': qauc, 'quantum_on_twin_adv': macro_auroc(Y, pq)})
    print('done', job, flush=True)
tr = [json.loads(l) for l in open(RES) if '"c2b_' in l]
for r in tr:
    print(f'twin{r["seed"]}: own AUROC {r["twin_clean"]:.4f} -> {r["twin_on_own_adv"]:.4f} | quantum {r["quantum_clean"]:.4f} -> {r["quantum_on_twin_adv"]:.4f} (drop {r["quantum_clean"]-r["quantum_on_twin_adv"]:.4f})')

print('\nHOW TO READ: if the quantum model uses the images little (CHECK 1: gray ~ clean, so MONET carries it), small attack drops mean "little to attack", not a defence.')
print('If strong direct attack (2a) and transfer (2b) also leave quantum nearly unchanged, while twins collapse, the robustness is genuine OR the image pathway is simply ignored; CHECK 1 separates the two.')
if not SMOKE and not out_of_time():
    import shutil; shutil.make_archive('/kaggle/working/step5_results', 'zip', OUT)
    print('zip MB:', round(os.path.getsize('/kaggle/working/step5_results.zip')/1e6, 1), '-> download from Output, upload as dataset, paste path.')
print('minutes used:', round((time.time()-T0)/60, 1))
