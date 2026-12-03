# ===== CELL 3b: END-TO-END SENSITIVITY on real images (CPU, accelerator OFF, ~5-10 min) =====
# Closes the caveat from Cell 3: "low gain in the core does not prove low gain end to end".
# For every model (Q-orig, Q201, Q202, twins T101-T105) on 96 real validation lesions it measures:
#   core   : spread and Jacobian of the 10->10 core at the REAL bottleneck values (not the uniform cube)
#   branch : Jacobian d h / d q of everything after the bottleneck (core + q2c + LayerNorm), h = 512-d branch output
#   input  : gradient of the per-lesion BCE w.r.t. both images; eps*||grad||_1 is the first-order loss increase an
#            8/255 sign attack can buy (the quantity PGD exploits)
# It also prints the gain factor g for the gain-matched twin (next training cell).
# Needs: milkydatset, skinmilk, qseeds-results, twin-results, model quantum-arc-v3-best.
import os, glob, json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(4); torch.manual_seed(0)
C3B_SMOKE = bool(int(os.environ.get('C3B_SMOKE', '0')))
C3B_ROOT = os.environ.get('C3B_ROOT', '/kaggle/input'); C3B_OUT = os.environ.get('C3B_OUT', '/kaggle/working')
C3B_N = 16 if C3B_SMOKE else 96; C3B_IMG = 64 if C3B_SMOKE else 224; C3B_BATCH = 8
NQ, NL = 10, 5
T0 = time.time()
C3B_CLASSES = ['AKIEC','BCC','BEN_OTH','BKL','DF','INF','MAL_OTH','MEL','NV','SCCKA','VASC']
C3B_MONET = ['MONET_ulceration_crust','MONET_hair','MONET_vasculature_vessels','MONET_erythema','MONET_pigmented',
             'MONET_gel_water_drop_fluid_dermoscopy_liquid','MONET_skin_markings_pen_ink_purple_pen']
C3B_MEAN = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1); C3B_STD = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)

def c3b_find(name):
    for sub in ('datasets/cvaravinda/qseeds-results', 'datasets/cvaravinda/twin-results', 'models/cvaravinda/quantum-arc-v3-best', ''):
        h = glob.glob(f'{C3B_ROOT}/{sub}/**/{name}', recursive=True) if sub else []
        if h: return h[0]
    raise SystemExit(f'{name} not found - attach qseeds-results, twin-results and the quantum-arc-v3-best model')

# ---- circuit simulator (identical to Steps 8c/9 and Cell 3) ----
_C3B_TAB = {}
def c3b_tables():
    if 'cpu' in _C3B_TAB: return _C3B_TAB['cpu']
    n = NQ; idx = np.arange(2**n); bits = ((idx[:, None] >> (n-1-np.arange(n))[None, :]) & 1).astype(np.int64)
    b = bits.copy(); sign = np.ones(2**n)
    for i in range(n): b[:, (i+1) % n] ^= b[:, i]
    for i in range(0, n-2, 2): b[:, i+2] ^= b[:, i]
    for i in range(n//2): sign *= np.where((b[:, i] & b[:, i+n//2]) == 1, -1.0, 1.0)
    newidx = (b * (1 << (n-1-np.arange(n)))[None, :]).sum(1); inv = np.empty_like(newidx); inv[newidx] = idx
    t = (torch.tensor(sign, dtype=torch.float32), torch.tensor(inv, dtype=torch.long), torch.tensor(1 - 2*bits, dtype=torch.float32))
    _C3B_TAB['cpu'] = t; return t
def c3b_unit(w):
    a, b, c = w[..., 0]/2, w[..., 1]/2, w[..., 2]/2; z = torch.zeros_like(a)
    def m(r00, r01, r10, r11): return torch.stack([torch.stack([r00, r01], -1), torch.stack([r10, r11], -1)], -2)
    RX = torch.complex(m(a.cos(), z, z, a.cos()), m(z, -a.sin(), -a.sin(), z))
    RY = torch.complex(m(b.cos(), -b.sin(), b.sin(), b.cos()), torch.zeros(*b.shape, 2, 2, dtype=b.dtype))
    RZ = torch.complex(m(c.cos(), z, z, c.cos()), m(-c.sin(), z, z, c.sin()))
    return (RZ @ RY @ RX).to(torch.complex64)
def c3b_circuit(x, w):
    n, B = NQ, x.shape[0]; sign, inv, zs = c3b_tables()
    q = torch.stack([(x*np.pi/2).cos(), (x*np.pi/2).sin()], -1); psi = q[:, 0]
    for i in range(1, n): psi = psi.unsqueeze(-1) * q[:, i].reshape(B, *([1]*i), 2)
    psi = psi.to(torch.complex64); U = c3b_unit(w.float())
    for l in range(NL):
        for i in range(n): psi = torch.movedim(torch.tensordot(psi, U[l, i], dims=([1+i], [1])), -1, 1+i)
        psi = ((psi.reshape(B, -1) * sign)[:, inv]).reshape(B, *([2]*n))
    H = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex64) / np.sqrt(2)
    for i in range(n): psi = torch.movedim(torch.tensordot(psi, H, dims=([1+i], [1])), -1, 1+i)
    return (psi.real**2 + psi.imag**2).reshape(B, -1) @ zs

# ---- one model class for both families: only the core differs ----
class c3b_Core(nn.Module):
    def __init__(s): super().__init__(); s.f = nn.Sequential(nn.Linear(10,7), nn.Tanh(), nn.Linear(7,10), nn.Tanh())
    def forward(s, q): return s.f(q)
class c3b_QFE(nn.Module):
    def __init__(self, quantum, out=512):
        super().__init__(); self.quantum = quantum
        self.enc = nn.Sequential(nn.Conv2d(3,64,3,stride=2,padding=1),nn.BatchNorm2d(64),nn.GELU(),nn.Conv2d(64,128,3,stride=2,padding=1),nn.BatchNorm2d(128),nn.GELU(),
            nn.Conv2d(128,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),nn.Conv2d(256,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.c2q = nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,NQ),nn.Tanh())
        if quantum: self.qw = nn.Parameter(torch.randn(NL,NQ,3)*0.1)
        else: self.core = c3b_Core()
        self.q2c = nn.Sequential(nn.Linear(NQ,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,out),nn.LayerNorm(out))
    def core_fn(self, q): return c3b_circuit(q, self.qw) if self.quantum else self.core(q)
    def after(self, q): return self.q2c(self.core_fn(q))
    def bottleneck(self, x): return self.c2q(self.enc(x))
    def forward(self, x): return self.after(self.bottleneck(x))
class c3b_ACRM(nn.Module):
    def __init__(self, fd=512, nc=7, cd=256, ncls=11, do=0.2):
        super().__init__(); self.nc = nc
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
        comb = torch.cat([final, fused.squeeze(1)], dim=-1)
        return {'diagnosis': self.diaghead(comb)}
class c3b_ARC(nn.Module):
    def __init__(self, quantum):
        super().__init__(); self.qfe_c = c3b_QFE(quantum); self.qfe_d = c3b_QFE(quantum); self.acrm = c3b_ACRM()
    def diag(self, ci, di, mo):     # pixel space [0,1] in; same first ACRM call as the attack scripts
        return self.acrm(self.qfe_c((ci-C3B_MEAN)/C3B_STD), self.qfe_d((di-C3B_MEAN)/C3B_STD), mo)['diagnosis']

def c3b_load(quantum, path, key):
    m = c3b_ARC(quantum); ck = torch.load(path, map_location='cpu', weights_only=False); sd = ck[key] if key in ck else ck
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if 'archead' not in k and 'cscorer' not in k]
    unexpected = [k for k in unexpected if 'archead' not in k and 'cscorer' not in k]
    if missing or unexpected: raise SystemExit(f'{os.path.basename(path)}: key mismatch, missing {missing[:4]} unexpected {unexpected[:4]}')
    m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m

# ---- data: first 96 validation lesions (same lesion-level split, seed 42) ----
if C3B_SMOKE:
    g = torch.Generator().manual_seed(0)
    CI = torch.rand(C3B_N,3,C3B_IMG,C3B_IMG,generator=g); DI = torch.rand(C3B_N,3,C3B_IMG,C3B_IMG,generator=g)
    MO = torch.rand(C3B_N,7,generator=g); LB = torch.zeros(C3B_N,11); LB[torch.arange(C3B_N), torch.arange(C3B_N)%11] = 1
else:
    import pandas as pd
    from PIL import Image
    from sklearn.model_selection import train_test_split
    BASE = f'{C3B_ROOT}/datasets/cvaravinda/milkydatset/MILK10_2024'
    TRP = f'{C3B_ROOT}/datasets/cvaravinda/skinmilk/MILK10_2024/MILK10k_Training_Input/MILK10k_Training_Input'
    gt = pd.read_csv(f'{BASE}/MILK10k_Training_GroundTruth.csv'); tm = pd.read_csv(f'{BASE}/MILK10k_Training_Metadata.csv')
    df = tm.merge(gt, on='lesion_id', how='left')
    df['image_path'] = df.apply(lambda r: os.path.join(TRP, r['lesion_id'], f"{r['isic_id']}.jpg"), axis=1)
    df = df[df['image_path'].apply(os.path.exists)].copy()
    tl, vl = train_test_split(df['lesion_id'].unique(), test_size=0.15, random_state=42)
    vs = df[df['lesion_id'].isin(vl)]
    def c3b_img(p):
        try: return torch.from_numpy(np.asarray(Image.open(p).convert('RGB').resize((C3B_IMG, C3B_IMG))).copy()).permute(2,0,1).float()/255.
        except Exception: return torch.zeros(3, C3B_IMG, C3B_IMG)
    CI=[];DI=[];MO=[];LB=[]
    for lid, d in vs.groupby('lesion_id', sort=False):
        if len(CI) == C3B_N: break
        cl = d[d['image_type']=='clinical: close-up']; dm = d[d['image_type']=='dermoscopic']
        CI.append(c3b_img(cl['image_path'].values[0]) if len(cl) else torch.zeros(3,C3B_IMG,C3B_IMG))
        DI.append(c3b_img(dm['image_path'].values[0]) if len(dm) else torch.zeros(3,C3B_IMG,C3B_IMG))
        MO.append(torch.tensor(d[C3B_MONET].mean().values.astype(np.float32))); LB.append(torch.tensor(d[C3B_CLASSES].iloc[0].values.astype(np.float32)))
    CI=torch.stack(CI); DI=torch.stack(DI); MO=torch.stack(MO); LB=torch.stack(LB)
print(f'{len(CI)} lesions loaded ({(time.time()-T0)/60:.1f} min){"  [SMOKE: random data, numbers meaningless]" if C3B_SMOKE else ""}')

# ---- measurements ----
def c3b_fd_jac(fn, Q, h=1e-2):           # central-difference Jacobian, (B, out, 10)
    cols = []
    for i in range(Q.shape[1]):
        e = torch.zeros_like(Q); e[:, i] = h
        cols.append((fn(Q+e) - fn(Q-e)) / (2*h))
    return torch.stack(cols, -1)
@torch.no_grad()
def c3b_branch_stats(qfe, X):
    Q = torch.cat([qfe.bottleneck((X[i:i+C3B_BATCH]-C3B_MEAN)/C3B_STD) for i in range(0, len(X), C3B_BATCH)])
    co = qfe.core_fn(Q); hb = qfe.after(Q)
    Jc = c3b_fd_jac(qfe.core_fn, Q); Jb = c3b_fd_jac(qfe.after, Q)
    return {'q_std': float(Q.std(0).mean()), 'q_absmean': float(Q.abs().mean()),
            'core_out_std': float(co.std(0).mean()), 'core_J_fro': float(Jc.flatten(1).norm(dim=1).mean()),
            'branch_h_std': float(hb.std(0).mean()), 'branch_J_fro': float(Jb.flatten(1).norm(dim=1).mean()),
            'branch_J_spec': float(torch.linalg.matrix_norm(Jb, ord=2).mean())}
def c3b_input_grad(m):
    L1 = []; P = []
    for i in range(0, len(CI), C3B_BATCH):
        ci = CI[i:i+C3B_BATCH].clone().requires_grad_(True); di = DI[i:i+C3B_BATCH].clone().requires_grad_(True)
        p = m.diag(ci, di, MO[i:i+C3B_BATCH]).clamp(1e-6, 1-1e-6)
        l = F.binary_cross_entropy(p, LB[i:i+C3B_BATCH], reduction='none').sum(1)
        gc, gd = torch.autograd.grad(l.sum(), [ci, di])
        L1.append(gc.abs().flatten(1).sum(1) + gd.abs().flatten(1).sum(1)); P.append(p.detach())
    L1 = torch.cat(L1)
    return {'grad_L1_median': float(L1.median()), 'grad_L1_mean': float(L1.mean()), 'lin_gain_eps8': float((8/255*L1).median())}

if C3B_SMOKE:   # write random checkpoints with the real key names so the loading path is exercised
    os.makedirs(f'{C3B_ROOT}/datasets/cvaravinda/qseeds-results', exist_ok=True); os.makedirs(f'{C3B_ROOT}/datasets/cvaravinda/twin-results', exist_ok=True)
    os.makedirs(f'{C3B_ROOT}/models/cvaravinda/quantum-arc-v3-best', exist_ok=True)
    torch.save({'model_state': c3b_ARC(True).state_dict()}, f'{C3B_ROOT}/models/cvaravinda/quantum-arc-v3-best/QUANTUM_ARC_v3_COMPLETE.pth')
    for s in (201, 202): torch.save({'model': c3b_ARC(True).state_dict()}, f'{C3B_ROOT}/datasets/cvaravinda/qseeds-results/qarc_s{s}_best.pth')
    for s in range(101, 106): torch.save({'model': c3b_ARC(False).state_dict()}, f'{C3B_ROOT}/datasets/cvaravinda/twin-results/twin_s{s}_best.pth')
SPECS = [('Q-orig', True, 'QUANTUM_ARC_v3_COMPLETE.pth', 'model_state'), ('Q201', True, 'qarc_s201_best.pth', 'model'),
         ('Q202', True, 'qarc_s202_best.pth', 'model')] + [(f'T{s}', False, f'twin_s{s}_best.pth', 'model') for s in range(101, 106)]
RES = {}
print('\n==== END-TO-END SENSITIVITY on real lesions (branch numbers = mean of clinical and dermoscopic branch) ====')
print('q_std: spread of the real bottleneck values | core: out_std, J_fro at those values | branch (core+q2c+LayerNorm): h_std, J_fro, J_spec | input: median ||dBCE/dpixels||_1 and eps8 x that')
print(f'{"model":7s} {"q_std":>6s} | {"core_sd":>7s} {"core_J":>6s} | {"br_h_sd":>7s} {"br_J":>7s} {"br_spec":>7s} | {"grad_L1":>8s} {"eps8*L1":>8s}')
for tag, qu, fn, key in SPECS:
    m = c3b_load(qu, c3b_find(fn), key)
    bc, bd = c3b_branch_stats(m.qfe_c, CI), c3b_branch_stats(m.qfe_d, DI)
    r = {k: (bc[k]+bd[k])/2 for k in bc}; r.update(c3b_input_grad(m)); r['quantum'] = qu; RES[tag] = r
    print(f'{tag:7s} {r["q_std"]:6.3f} | {r["core_out_std"]:7.4f} {r["core_J_fro"]:6.3f} | {r["branch_h_std"]:7.3f} {r["branch_J_fro"]:7.2f} {r["branch_J_spec"]:7.2f} | {r["grad_L1_median"]:8.2f} {r["lin_gain_eps8"]:8.3f}', flush=True)

Qt = [t for t in RES if RES[t]['quantum']]; Tt = [t for t in RES if not RES[t]['quantum']]
def c3b_m(tags, k): return float(np.mean([RES[t][k] for t in tags]))
print('\n==== RATIOS twin / quantum (means over models) ====')
for k in ('core_out_std', 'core_J_fro', 'branch_h_std', 'branch_J_fro', 'grad_L1_median'):
    print(f'{k:15s} quantum {c3b_m(Qt,k):9.4f} | twin {c3b_m(Tt,k):9.4f} | twin/quantum {c3b_m(Tt,k)/max(c3b_m(Qt,k),1e-12):6.2f}x')
g_sd = c3b_m(Qt,'core_out_std')/c3b_m(Tt,'core_out_std'); g_j = c3b_m(Qt,'core_J_fro')/c3b_m(Tt,'core_J_fro')
print(f'\nGAIN FOR THE GAIN-MATCHED TWIN (output of the twin core multiplied by a fixed g):')
print(f'  g matched on output spread = {g_sd:.4f} | g matched on Jacobian = {g_j:.4f}  -> paste both lines back; I will pick g for the training cell')
RES['_gain'] = {'g_out_std': g_sd, 'g_jac': g_j, 'n_lesions': int(len(CI))}
os.makedirs(C3B_OUT, exist_ok=True); json.dump(RES, open(f'{C3B_OUT}/cell3b_endtoend.json', 'w'), indent=1)
print(f'saved {C3B_OUT}/cell3b_endtoend.json | minutes used {(time.time()-T0)/60:.1f}')
