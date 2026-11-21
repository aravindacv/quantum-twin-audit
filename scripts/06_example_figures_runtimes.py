# ================================================================
# PAPER 2 - STEP 7: REAL EXAMPLE FIGURES (clean vs attacked, Grad-CAM, probabilities) + measured run times
# Needs: GPU (T4), the same Kaggle inputs/model as Blocks 1-4.
# Needs also: twin-results dataset (twin_s*_best.pth). Writes /kaggle/working/step7/*.png (download them and attach in chat). ~10-20 min.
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
N_EVAL   = 4
CHUNK    = 4 if SMOKE else 100
BATCH    = 4 if SMOKE else 8
EPS_PIX  = [2/255, 4/255, 8/255]         # L_inf in [0,1] pixel space
STEPS    = 3 if SMOKE else 20
RESTARTS = 1
EPS_I    = 8
KINDS    = ['bce','margin']
BOOT_B   = 200 if SMOKE else 2000
SEEDS    = [101,102] if SMOKE else [101,102,103,104,105]
ATTACKS  = ['bce', 'margin']             # worst case of the two is reported
PROBE_DELTA = 2/255                      # PDIS probe magnitude
TIME_LIMIT_MIN = 170
BOOT_B   = 200 if SMOKE else 1000
OUT = '/tmp/step7_smoke' if SMOKE else '/kaggle/working/step7'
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
    LB = torch.zeros(N_EVAL,11); LB[torch.arange(N_EVAL), torch.tensor([7,1,8,3])] = 1; IDS = [f'S{i}' for i in range(N_EVAL)]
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
    single = lab[lab.sum(axis=1) == 1]
    pick = [single.index[single[c] == 1][0] for c in ['MEL','BCC','NV','BKL']]   # rule fixed in advance: first single-label validation lesion per class
    sub = val_split[val_split['lesion_id'].isin(pick)]
    def load_img(path):
        try:
            im = Image.open(path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
            return torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/255.
        except Exception:
            return torch.zeros(3, IMG_SIZE, IMG_SIZE)
    CI=[];DI=[];MO=[];LB=[];IDS=[]
    for lid, d in sub.groupby('lesion_id', sort=False):
        IDS.append(lid)
        cl = d[d['image_type']=='clinical: close-up']; dm = d[d['image_type']=='dermoscopic']
        CI.append(load_img(cl['image_path'].values[0]) if len(cl) else torch.zeros(3,IMG_SIZE,IMG_SIZE))
        DI.append(load_img(dm['image_path'].values[0]) if len(dm) else torch.zeros(3,IMG_SIZE,IMG_SIZE))
        MO.append(torch.tensor(d[MONET_FEATURES].mean().values.astype(np.float32)))
        LB.append(torch.tensor(d[CLASSES].iloc[0].values.astype(np.float32)))
    CI=torch.stack(CI); DI=torch.stack(DI); MO=torch.stack(MO); LB=torch.stack(LB)
print(f'data: {len(CI)} lesions | classes present: {int((LB.sum(0)>0).sum())}/11 | positives per class: {LB.sum(0).int().tolist()}')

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



# ===== Step 7: attack the 4 pre-selected lesions with BOTH models (PGD 20 steps, eps=8/255, BCE) =====
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
twin = twins[101] if 101 in twins else list(twins.values())[0]
models = {'Quantum': model, 'Twin (seed 101)': twin}
EPS = 8/255
res = {}
for name, m in models.items():
    xc, xd = pgd_run(m, CI.to(device), DI.to(device), MO.to(device), LB.to(device), EPS, 'bce', STEPS, 1)
    with torch.no_grad():
        p_adv = fwd(m, xc, xd, MO.to(device)).cpu().numpy(); p_cl = fwd(m, CI.to(device), DI.to(device), MO.to(device)).cpu().numpy()
    res[name] = dict(xc=xc.cpu(), xd=xd.cpu(), p_adv=p_adv, p_cl=p_cl)
cls_of = [CLASSES[int(LB[i].argmax())] for i in range(len(CI))]
print('lesions:', list(zip(IDS, cls_of)))
for name in models:
    r = res[name]
    for i in range(len(CI)):
        print(f'{name:16s} {IDS[i]} true={cls_of[i]:6s} clean top1={CLASSES[int(r["p_cl"][i].argmax())]:7s} ({r["p_cl"][i].max():.2f}) -> adv top1={CLASSES[int(r["p_adv"][i].argmax())]:7s} ({r["p_adv"][i].max():.2f})  max|delta|={float((r["xd"][i]-DI[i]).abs().max())*255:.1f}/255')

def im(t): return t.permute(1,2,0).clamp(0,1).numpy()
def pert(a, b): return im(((a-b)/(2*EPS)+0.5))       # perturbation amplified so +-eps spans the grey range
n = len(CI)
fig, ax = plt.subplots(n, 6, figsize=(10, 1.7*n))
ax = np.atleast_2d(ax)
titles = ['Clinical (clean)', 'Dermoscopic (clean)', 'Derm. attacked\n(quantum)', 'Derm. attacked\n(twin)', 'Perturbation\n(quantum)', 'Perturbation\n(twin)']
for i in range(n):
    ims = [im(CI[i]), im(DI[i]), im(res['Quantum']['xd'][i]), im(res['Twin (seed 101)']['xd'][i]), pert(res['Quantum']['xd'][i], DI[i]), pert(res['Twin (seed 101)']['xd'][i], DI[i])]
    for j in range(6):
        ax[i,j].imshow(ims[j]); ax[i,j].axis('off')
        if i == 0: ax[i,j].set_title(titles[j], fontsize=7)
    ax[i,0].text(-0.05, 0.5, f'{IDS[i]}\n{cls_of[i]}', transform=ax[i,0].transAxes, ha='right', va='center', fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_examples.png', dpi=200); plt.close()

# probabilities: clean vs attacked, both models
fig, ax = plt.subplots(1, n, figsize=(2.6*n, 2.4)); ax = np.atleast_1d(ax)
w = 0.2; x = np.arange(11)
for i in range(n):
    ax[i].bar(x-1.5*w, res['Quantum']['p_cl'][i], w, color='#0072B2', label='Quantum clean')
    ax[i].bar(x-0.5*w, res['Quantum']['p_adv'][i], w, color='#56B4E9', label='Quantum attacked')
    ax[i].bar(x+0.5*w, res['Twin (seed 101)']['p_cl'][i], w, color='#D55E00', label='Twin clean')
    ax[i].bar(x+1.5*w, res['Twin (seed 101)']['p_adv'][i], w, color='#E69F00', label='Twin attacked')
    ax[i].set_xticks(x); ax[i].set_xticklabels(CLASSES, rotation=90, fontsize=5); ax[i].set_ylim(0, 1); ax[i].set_title(f'{IDS[i]} (true {cls_of[i]})', fontsize=7)
    if i == 0: ax[i].legend(fontsize=5, frameon=False)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_probs.png', dpi=200); plt.close()

# Grad-CAM on the dermoscopic encoder (last conv block), target = clean top-1 class, clean vs attacked, both models
def gradcam(m, ci, di, mo, target, x_override=None):
    feats = {}
    layer = m.qfe_d.enc[11]
    h = layer.register_forward_hook(lambda mod, inp, out: feats.setdefault('a', out))   # keep the FIRST call: it feeds the diagnosis path
    xd = (di if x_override is None else x_override).clone().requires_grad_(True)
    with torch.backends.cudnn.flags(enabled=False):
        out = fwd(m, ci, xd, mo); score = out[:, target].sum()
        A = feats['a']; g = torch.autograd.grad(score, A)[0]
    h.remove()
    wts = g.mean(dim=(2,3), keepdim=True); cam = F.relu((wts*A).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=di.shape[-2:], mode='bilinear', align_corners=False)[:,0]
    cam = cam - cam.amin(dim=(1,2), keepdim=True); cam = cam / (cam.amax(dim=(1,2), keepdim=True) + 1e-8)
    return cam.detach().cpu().numpy()
fig, ax = plt.subplots(n, 5, figsize=(8.5, 1.7*n)); ax = np.atleast_2d(ax)
ct = ['Dermoscopic', 'Quantum: clean', 'Quantum: attacked', 'Twin: clean', 'Twin: attacked']
for i in range(n):
    ci_, di_, mo_ = CI[i:i+1].to(device), DI[i:i+1].to(device), MO[i:i+1].to(device)
    tq = int(res['Quantum']['p_cl'][i].argmax()); tt = int(res['Twin (seed 101)']['p_cl'][i].argmax())
    cams = [gradcam(model, ci_, di_, mo_, tq)[0],
            gradcam(model, ci_, di_, mo_, tq, res['Quantum']['xd'][i:i+1].to(device))[0],
            gradcam(twin, ci_, di_, mo_, tt)[0],
            gradcam(twin, ci_, di_, mo_, tt, res['Twin (seed 101)']['xd'][i:i+1].to(device))[0]]
    base = [im(DI[i]), im(DI[i]), im(res['Quantum']['xd'][i]), im(DI[i]), im(res['Twin (seed 101)']['xd'][i])]
    ax[i,0].imshow(base[0]); ax[i,0].axis('off')
    for j, c in enumerate(cams):
        ax[i,j+1].imshow(base[j+1]); ax[i,j+1].imshow(c, cmap='jet', alpha=0.45); ax[i,j+1].axis('off')
    if i == 0:
        for j in range(5): ax[0,j].set_title(ct[j], fontsize=7)
    ax[i,0].text(-0.05, 0.5, f'{IDS[i]}\n{cls_of[i]}', transform=ax[i,0].transAxes, ha='right', va='center', fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_gradcam.png', dpi=200); plt.close()

# ===== measured run times on this machine =====
def timeit(fn, reps=10):
    if device.type == 'cuda': torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps): fn()
    if device.type == 'cuda': torch.cuda.synchronize()
    return (time.time()-t)/reps
print('\n==== RUN TIMES (this GPU) ====')
for name, m in models.items():
    one = lambda: fwd(m, CI[:1].to(device), DI[:1].to(device), MO[:1].to(device))
    with torch.no_grad(): t1 = timeit(one)
    b8 = lambda: fwd(m, CI[:4].to(device), DI[:4].to(device), MO[:4].to(device))
    with torch.no_grad(): t4 = timeit(b8, 5)
    tp = timeit(lambda: pgd_run(m, CI[:4].to(device), DI[:4].to(device), MO[:4].to(device), LB[:4].to(device), EPS, 'bce', STEPS, 1), 1)
    print(f'{name:16s} clean inference, 1 lesion: {t1*1000:.0f} ms | batch of {min(4,n)}: {t4*1000:.0f} ms | 20-step PGD, batch of {min(4,n)}: {tp:.1f} s')
if not SMOKE:
    import shutil; shutil.make_archive('/kaggle/working/step7_results', 'zip', OUT)
    print('zip MB:', round(os.path.getsize('/kaggle/working/step7_results.zip')/1e6, 1), '-> download, then attach the 3 PNGs here in chat.')
print('minutes used:', round((time.time()-T0)/60, 1))
