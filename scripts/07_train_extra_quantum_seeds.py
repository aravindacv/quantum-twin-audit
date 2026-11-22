# ================================================================
# PAPER 2 - STEP 8b: EXTRA QUANTUM SEEDS (fast batched circuit, self-checked) (same recipe as the twins; real 10-qubit circuit)
# Resumable per epoch. Needs GPU T4. Read the TIMING PROBE line first.
# ================================================================
import os, sys, json, time, math, warnings, subprocess
warnings.filterwarnings('ignore')
subprocess.run([sys.executable, '-m', 'pip', 'install', 'pennylane', 'pennylane-lightning', '--quiet'], capture_output=True)
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEEDS      = [201, 202]
FAST_FORWARD = False   # True = each QFE once per batch (~2x faster, small recipe change)
EPOCHS     = 15
BATCH      = 12
IMG_SIZE   = 224
TIME_LIMIT_MIN = 690
OUT = '/kaggle/working/qseeds'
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

import pandas as pd
from PIL import Image
from torchvision import transforms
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
train_split, val_split = df[df['lesion_id'].isin(tl)], df[df['lesion_id'].isin(vl)]
cc = gt_df[CLASSES].sum(); rw = (cc.max()/(cc+1e-6)).values
class_weights = torch.tensor(np.clip(rw, 1.0, 10.0), dtype=torch.float32).to(device)
train_tfm = transforms.Compose([transforms.Resize((IMG_SIZE,IMG_SIZE)), transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(), transforms.RandomRotation(15), transforms.ColorJitter(0.2,0.2,0.1), transforms.ToTensor()])
val_tfm = transforms.Compose([transforms.Resize((IMG_SIZE,IMG_SIZE)), transforms.ToTensor()])
class MILKDS(Dataset):
    def __init__(s, d, tfm):
        s.g = d.groupby('lesion_id', sort=False); s.ids = list(s.g.groups.keys()); s.tfm = tfm
    def __len__(s): return len(s.ids)
    def _img(s, p):
        try: return s.tfm(Image.open(p).convert('RGB'))
        except Exception: return torch.zeros(3, IMG_SIZE, IMG_SIZE)
    def __getitem__(s, i):
        d = s.g.get_group(s.ids[i]); row = d.iloc[0]
        cl = d[d['image_type']=='clinical: close-up']; dm = d[d['image_type']=='dermoscopic']
        st = row.get('skin_tone_class', 0); st = 0 if st != st else int(st)
        return {'clinical': s._img(cl['image_path'].values[0]) if len(cl) else torch.zeros(3,IMG_SIZE,IMG_SIZE),
                'dermoscopic': s._img(dm['image_path'].values[0]) if len(dm) else torch.zeros(3,IMG_SIZE,IMG_SIZE),
                'monet': torch.tensor(d[MONET_FEATURES].mean().values.astype(np.float32)),
                'labels': torch.tensor(d[CLASSES].iloc[0].values.astype(np.float32)), 'skin_tone': torch.tensor(st)}
train_ds, val_ds = MILKDS(train_split, train_tfm), MILKDS(val_split, val_tfm)
def lesion_arrays(d):
    g = d.groupby('lesion_id', sort=False)
    return (np.stack([x[MONET_FEATURES].mean().values.astype(np.float32) for _, x in g]),
            np.stack([x[CLASSES].iloc[0].values.astype(np.float32) for _, x in g]))
MO_va, Y_va = lesion_arrays(val_split)
print(f'train lesions {len(train_ds)} | val lesions {len(val_ds)}')

def macro_auroc(y, p):
    a = [roc_auc_score(y[:,c], p[:,c]) for c in range(y.shape[1]) if y[:,c].sum() > 0 and (1-y[:,c]).sum() > 0]
    return float(np.mean(a)) if a else float('nan')

N_QUBITS, N_LAYERS = 10, 5
import pennylane as qml
def _circ_body(inputs, weights):
    for i in range(N_QUBITS):
        qml.RY(inputs[..., i]*np.pi, wires=i)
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
# reference implementation (what the original model used): lightning + adjoint, one lesion at a time
_q_ref = qml.QNode(_circ_body, qml.device('lightning.qubit', wires=N_QUBITS), interface='torch', diff_method='adjoint')
# fast implementation: the SAME circuit as an exact state-vector simulation written in PyTorch (whole batch, stays on the GPU)
# single-qubit rotations act per layer as one 2x2 unitary per qubit; CNOT/CZ layers are a fixed permutation and sign vector
_TAB = {}
def _tables(dev):
    if dev in _TAB: return _TAB[dev]
    n = N_QUBITS; idx = np.arange(2**n)
    bits = ((idx[:, None] >> (n-1-np.arange(n))[None, :]) & 1).astype(np.int64)   # wire 0 = most significant bit
    b = bits.copy(); sign = np.ones(2**n)
    for i in range(n): b[:, (i+1) % n] ^= b[:, i]                                  # CNOT ring i -> i+1
    for i in range(0, n-2, 2): b[:, i+2] ^= b[:, i]                                # CNOT i -> i+2
    for i in range(n//2): sign *= np.where((b[:, i] & b[:, i+n//2]) == 1, -1.0, 1.0)   # CZ i, i+n/2
    newidx = (b * (1 << (n-1-np.arange(n)))[None, :]).sum(1)                       # basis state b -> b'
    inv = np.empty_like(newidx); inv[newidx] = idx                                  # inv[b'] = b
    t = (torch.tensor(sign, dtype=torch.float32, device=dev), torch.tensor(inv, dtype=torch.long, device=dev),
         torch.tensor(1 - 2*bits, dtype=torch.float32, device=dev))
    _TAB[dev] = t; return t
def _unitaries(w):                                    # w (L,n,3) -> U = RZ(c) RY(b) RX(a), shape (L,n,2,2) complex64
    a, b, c = w[..., 0]/2, w[..., 1]/2, w[..., 2]/2
    z = torch.zeros_like(a)
    def m(r00, r01, r10, r11): return torch.stack([torch.stack([r00, r01], -1), torch.stack([r10, r11], -1)], -2)
    RX = torch.complex(m(a.cos(), z, z, a.cos()), m(z, -a.sin(), -a.sin(), z))
    RY = torch.complex(m(b.cos(), -b.sin(), b.sin(), b.cos()), torch.zeros(*b.shape, 2, 2, dtype=b.dtype, device=b.device))
    RZ = torch.complex(m(c.cos(), z, z, c.cos()), m(-c.sin(), z, z, c.sin()))
    return (RZ @ RY @ RX).to(torch.complex64)
def sim_circuit(x, w):                                # x (B,n) real, w (L,n,3) real -> <Z_i> (B,n)
    n, B = N_QUBITS, x.shape[0]; dev = x.device
    sign, inv, zs = _tables(dev)
    q = torch.stack([(x*np.pi/2).cos(), (x*np.pi/2).sin()], -1)                    # RY(pi x)|0> amplitudes (B,n,2)
    psi = q[:, 0]
    for i in range(1, n): psi = psi.unsqueeze(-1) * q[:, i].reshape(B, *([1]*i), 2)
    psi = psi.to(torch.complex64)                                                   # (B,2,...,2)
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
USE_FAST_CIRCUIT = True
def quantum_batch(qi, w):
    if USE_FAST_CIRCUIT:
        return sim_circuit(qi, w)
    return torch.stack([torch.stack(_q_ref(qi[i], w)) for i in range(qi.shape[0])])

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
        B = x.shape[0]; qi = self.c2q(self.enc(x))
        qo = quantum_batch(qi, self.qw)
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
        if FAST_FORWARD:
            fc, fd = self.qfe_c(ci), self.qfe_d(di)
            return self.acrm(fc, fd, mo), self.acrm(fd, fc, mo)
        co = self.acrm(self.qfe_c(ci), self.qfe_d(di), mo)
        do = self.acrm(self.qfe_d(di), self.qfe_c(ci), mo)
        return co, do

def fwd2(m, ci, di, mo):
    return m((ci-MEAN)/STD, (di-MEAN)/STD, mo)

class FocalLoss_v3(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25, class_weights=None):
        super().__init__(); self.gamma, self.alpha, self.cw = gamma, alpha, class_weights
    def focal_bce(self, pred, target):
        bce = F.binary_cross_entropy(pred, target, reduction='none'); pt = torch.exp(-bce)
        focal = self.alpha*(1-pt)**self.gamma*bce
        if self.cw is not None: focal = focal*self.cw.unsqueeze(0).expand_as(focal)
        return focal.mean()
    def emd(self, a, b):
        sa,_ = torch.sort(a, dim=-1); sb,_ = torch.sort(b, dim=-1)
        return torch.mean(torch.abs(sa-sb), dim=-1)
    def forward(self, co, do, labels, skin_tones, epoch=0):
        lc = self.focal_bce(co['diagnosis'], labels)
        w = min(0.4, 0.05+epoch*0.025)
        B = co['concept_activations'].shape[0]; stc_l = []
        for i in range(B):
            for j in range(i+1, B):
                if (labels[i]*labels[j]).sum() > 0 and skin_tones[i] != skin_tones[j]:
                    stc_l.append(self.emd(co['concept_activations'][i].unsqueeze(0), co['concept_activations'][j].unsqueeze(0)))
        stc = (torch.stack(stc_l).mean()*w if stc_l else torch.tensor(0.0, device=labels.device, requires_grad=True))
        mc = w*self.emd(co['concept_activations'], do['concept_activations']).mean()
        arc_reg = (1.0 - co['arc_score']).mean()
        return lc + stc + mc + 0.1*arc_reg

@torch.no_grad()
def evaluate(model, loader):
    model.eval(); P = []
    for b in loader:
        co,_ = fwd2(model, b['clinical'].to(device), b['dermoscopic'].to(device), b['monet'].to(device))
        P.append(co['diagnosis'].cpu())
    return torch.cat(P).numpy()

# ---------------- self-check: fast circuit == reference circuit (forward and gradients), plus timing ----------------
def _sync():
    if device.type == 'cuda': torch.cuda.synchronize()
_g = torch.Generator().manual_seed(0)
_x0 = torch.tanh(torch.randn(BATCH, N_QUBITS, generator=_g))
_w0 = torch.randn(N_LAYERS, N_QUBITS, 3, generator=_g)*0.1
def _run(fast):
    global USE_FAST_CIRCUIT
    USE_FAST_CIRCUIT = fast
    x = _x0.clone().to(device).requires_grad_(True); w = _w0.clone().to(device).requires_grad_(True)
    o = quantum_batch(x, w).float(); o.pow(2).sum().backward()
    return o.detach().cpu(), x.grad.detach().cpu(), w.grad.detach().cpu()
_r = _run(False)
try:
    _f = _run(True); _d = [float((a-b).abs().max()) for a, b in zip(_r, _f)]
except Exception as _e:
    print('fast circuit failed on this device -> using reference circuit:', repr(_e)[:200]); _d = [1.0, 1.0, 1.0]
print(f'CIRCUIT CHECK max abs diff: outputs {_d[0]:.2e} | grad inputs {_d[1]:.2e} | grad weights {_d[2]:.2e}')
for _name, _fast in ([('reference (lightning, per lesion)', False)] + ([('fast (torch simulator, batched)', True)] if max(_d) < 1e-4 else [])):
    _run(_fast); _sync(); _t = time.time()
    for _ in range(3): _run(_fast)
    _sync(); print(f'   {_name}: {(time.time()-_t)/3:.3f} s per circuit call of {BATCH} lesions (fwd+bwd)')
USE_FAST_CIRCUIT = max(_d) < 1e-4
print('USING', 'FAST batched circuit' if USE_FAST_CIRCUIT else 'REFERENCE circuit (check failed)')

def done_jobs():
    if not os.path.exists(RES): return set()
    return {json.loads(l)['job'] for l in open(RES) if l.strip()}
def log(rec):
    with open(RES, 'a') as f: f.write(json.dumps(rec) + '\n')
def out_of_time(): return (time.time()-T0)/60 > TIME_LIMIT_MIN

nw = 4
val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=nw)
done = done_jobs()
EVAL_N = min(200, len(val_ds))
stopped = False
for seed in SEEDS:
    if f'qarc_s{seed}_done' in done: continue
    torch.manual_seed(seed); np.random.seed(seed)
    model = QuantumARC_v3().to(device)
    crit = FocalLoss_v3(class_weights=class_weights)
    qparams = [p for n_, p in model.named_parameters() if n_.endswith('.qw')]
    cparams = [p for n_, p in model.named_parameters() if not n_.endswith('.qw')]
    opt = AdamW([{'params': cparams, 'lr': 2e-4}, {'params': qparams, 'lr': 5e-6}], weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=nw, generator=gen, drop_last=False)
    sched = OneCycleLR(opt, max_lr=[2e-4, 5e-6], epochs=EPOCHS, steps_per_epoch=len(train_loader), pct_start=0.20,
                       anneal_strategy='cos', div_factor=25.0, final_div_factor=1e4)
    last, best_p = f'{OUT}/qarc_s{seed}_last.pth', f'{OUT}/qarc_s{seed}_best.pth'
    start_ep, best = 0, -1.0
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        start_ep, best = ck['epoch']+1, ck['best']; print(f'seed {seed}: resumed at epoch {start_ep}')
    for ep in range(start_ep, EPOCHS):
        if out_of_time():
            print('TIME LIMIT reached - run this cell again to resume.'); stopped = True; break
        t1 = time.time(); model.train(); tot = n = 0
        for b in train_loader:
            if n == 1: tb = time.time()
            ci, di, mo = b['clinical'].to(device), b['dermoscopic'].to(device), b['monet'].to(device)
            lb, st = b['labels'].to(device), b['skin_tone'].to(device)
            co, do = fwd2(model, ci, di, mo)
            loss = crit(co, do, lb, st, epoch=ep)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += loss.item(); n += 1
            if n == 6 and ep == start_ep and not globals().get('_prof_done'):
                _prof_done = True; spb = (time.time()-t1)/6
                print(f'TIMING PROBE: {spb:.1f} s/batch (batch {BATCH}) -> ~{spb*len(train_loader)/60:.0f} min/epoch, ~{spb*len(train_loader)*EPOCHS/3600:.1f} h per seed for {EPOCHS} epochs (FAST_FORWARD={FAST_FORWARD}, fast circuit={USE_FAST_CIRCUIT})')
        P = evaluate(model, val_loader)
        a_all, a_200 = macro_auroc(Y_va, P), macro_auroc(Y_va[:EVAL_N], P[:EVAL_N])
        if a_all > best:
            best = a_all; torch.save({'model': model.state_dict(), 'epoch': ep, 'val_auroc': a_all}, best_p)
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'epoch': ep, 'best': best}, last)
        log({'job': f'qarc_s{seed}_e{ep}', 'seed': seed, 'epoch': ep, 'loss': tot/max(n,1), 'val_auroc_all': a_all,
             'val_auroc_first200': a_200, 'best_val_auroc': best, 'sec': round(time.time()-t1)})
        print(f'seed {seed} ep {ep+1}/{EPOCHS} loss {tot/max(n,1):.4f} val AUROC {a_all:.4f} (first200 {a_200:.4f}) best {best:.4f} | {time.time()-t1:.0f}s')
    if stopped: break
    log({'job': f'qarc_s{seed}_done', 'seed': seed, 'best_val_auroc': best})

rows = [json.loads(l) for l in open(RES) if l.strip()]
fin = [r for r in rows if r['job'].endswith('_done')]
if fin:
    b = np.array([r['best_val_auroc'] for r in fin])
    print(f'\n==== QUANTUM EXTRA-SEED SUMMARY: {len(fin)} seeds | best val AUROC mean {b.mean():.4f} sd {b.std(ddof=1) if len(b)>1 else float("nan"):.4f} | per-seed {np.round(b,4).tolist()}')
if not stopped:
    import shutil; shutil.make_archive('/kaggle/working/qseeds_results', 'zip', OUT)
    print('zip MB:', round(os.path.getsize('/kaggle/working/qseeds_results.zip')/1e6, 1),
          '-> download /kaggle/working/qseeds_results.zip, upload as a Kaggle dataset, paste me the path.')
print('minutes used:', round((time.time()-T0)/60, 1))