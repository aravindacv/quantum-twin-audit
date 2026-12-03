# ===== CELL 3: mechanism check on CPU (no images needed, ~2-5 min) =====
# Q1: did the circuit weights of Q201/Q202 move away from their random start?  (init is re-created from the training seed)
# Q2: how sensitive is the core block (circuit vs twin tanh network) to its 10 inputs?  (Jacobian over the bottleneck cube)
# Needs: datasets qseeds-results (qarc_s201/202_best.pth), twin-results (twin_s101-105_best.pth), model quantum-arc-v3-best (QUANTUM_ARC_v3_COMPLETE.pth). Accelerator OFF.
import os, glob, json, math
import numpy as np, torch, torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
torch.set_num_threads(4)
C3_ROOT = os.environ.get('C3_ROOT', '/kaggle/input'); C3_OUT = os.environ.get('C3_OUT', '/kaggle/working')
NQ, NL = 10, 5
def c3_find(name):
    h = glob.glob(f'{C3_ROOT}/**/{name}', recursive=True)
    if not h: raise SystemExit(f'file {name} not found under {C3_ROOT} - attach the dataset that holds it')
    return h[0]

# ---- exact copies of the model pieces needed to re-create the initial weights (same layer order = same random stream) ----
class c3_QFE(nn.Module):               # quantum branch (step 8b)
    def __init__(self, out=512):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3,64,3,stride=2,padding=1),nn.BatchNorm2d(64),nn.GELU(),nn.Conv2d(64,128,3,stride=2,padding=1),nn.BatchNorm2d(128),nn.GELU(),
            nn.Conv2d(128,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),nn.Conv2d(256,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.c2q = nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,NQ),nn.Tanh())
        self.qw  = nn.Parameter(torch.randn(NL,NQ,3)*0.1)
        self.q2c = nn.Sequential(nn.Linear(NQ,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,out),nn.LayerNorm(out))
class c3_Core(nn.Module):
    def __init__(s):
        super().__init__(); s.f = nn.Sequential(nn.Linear(10,7), nn.Tanh(), nn.Linear(7,10), nn.Tanh())
    def forward(s, q): return s.f(q)
class c3_TQFE(nn.Module):              # twin branch (step 3)
    def __init__(self, out=512):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3,64,3,stride=2,padding=1),nn.BatchNorm2d(64),nn.GELU(),nn.Conv2d(64,128,3,stride=2,padding=1),nn.BatchNorm2d(128),nn.GELU(),
            nn.Conv2d(128,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),nn.Conv2d(256,256,3,stride=2,padding=1),nn.BatchNorm2d(256),nn.GELU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.c2q = nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,10),nn.Tanh())
        self.core = c3_Core()
        self.q2c = nn.Sequential(nn.Linear(10,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,out),nn.LayerNorm(out))

# ---- exact state-vector simulator of the circuit (copied from step 8b; verified there against PennyLane to 8e-8) ----
_TAB = {}
def c3_tables(dev):
    if dev in _TAB: return _TAB[dev]
    n = NQ; idx = np.arange(2**n)
    bits = ((idx[:, None] >> (n-1-np.arange(n))[None, :]) & 1).astype(np.int64)
    b = bits.copy(); sign = np.ones(2**n)
    for i in range(n): b[:, (i+1) % n] ^= b[:, i]
    for i in range(0, n-2, 2): b[:, i+2] ^= b[:, i]
    for i in range(n//2): sign *= np.where((b[:, i] & b[:, i+n//2]) == 1, -1.0, 1.0)
    newidx = (b * (1 << (n-1-np.arange(n)))[None, :]).sum(1)
    inv = np.empty_like(newidx); inv[newidx] = idx
    t = (torch.tensor(sign, dtype=torch.float32, device=dev), torch.tensor(inv, dtype=torch.long, device=dev), torch.tensor(1 - 2*bits, dtype=torch.float32, device=dev))
    _TAB[dev] = t; return t
def c3_unit(w):
    a, b, c = w[..., 0]/2, w[..., 1]/2, w[..., 2]/2; z = torch.zeros_like(a)
    def m(r00, r01, r10, r11): return torch.stack([torch.stack([r00, r01], -1), torch.stack([r10, r11], -1)], -2)
    RX = torch.complex(m(a.cos(), z, z, a.cos()), m(z, -a.sin(), -a.sin(), z))
    RY = torch.complex(m(b.cos(), -b.sin(), b.sin(), b.cos()), torch.zeros(*b.shape, 2, 2, dtype=b.dtype))
    RZ = torch.complex(m(c.cos(), z, z, c.cos()), m(-c.sin(), z, z, c.sin()))
    return (RZ @ RY @ RX).to(torch.complex64)
def c3_circuit(x, w):
    n, B = NQ, x.shape[0]; sign, inv, zs = c3_tables(x.device)
    q = torch.stack([(x*np.pi/2).cos(), (x*np.pi/2).sin()], -1); psi = q[:, 0]
    for i in range(1, n): psi = psi.unsqueeze(-1) * q[:, i].reshape(B, *([1]*i), 2)
    psi = psi.to(torch.complex64); U = c3_unit(w.float())
    for l in range(NL):
        for i in range(n): psi = torch.movedim(torch.tensordot(psi, U[l, i], dims=([1+i], [1])), -1, 1+i)
        psi = ((psi.reshape(B, -1) * sign)[:, inv]).reshape(B, *([2]*n))
    H = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex64) / np.sqrt(2)
    for i in range(n): psi = torch.movedim(torch.tensordot(psi, H, dims=([1+i], [1])), -1, 1+i)
    return (psi.real**2 + psi.imag**2).reshape(B, -1) @ zs

# ---- core-block sensitivity: J = d core(x) / d x, per sample, over the 10-d bottleneck cube ----
def c3_jac(fn, X):
    X = X.clone().requires_grad_(True); out = fn(X); J = []
    for i in range(out.shape[1]):
        g, = torch.autograd.grad(out[:, i].sum(), X, retain_graph=True); J.append(g)
    J = torch.stack(J, 1).detach()                                   # (B, out, in)
    return J, out.detach()
def c3_stats(fn, X):
    J, out = c3_jac(fn, X)
    return {'fro': float(J.flatten(1).norm(dim=1).mean()), 'spec': float(torch.linalg.matrix_norm(J, ord=2).mean()), 'out_std': float(out.std(0).mean())}
g = torch.Generator().manual_seed(0)
XW = (torch.rand(192, NQ, generator=g)*2-1)          # wide: uniform on the whole cube
XN = 0.3*(torch.rand(192, NQ, generator=g)*2-1)      # narrow: near the centre
def c3_core_stats(fn):
    return {'wide': c3_stats(fn, XW), 'narrow': c3_stats(fn, XN)}

# ---- A) did the circuit weights move? ----
def c3_ld(p, key):
    ck = torch.load(p, map_location='cpu', weights_only=False); return ck[key] if key in ck else ck
print('==== A) CIRCUIT-WEIGHT DRIFT (final weights vs the random start re-created from the seed) ====')
steps = 372*15                                        # 4,454 training lesions / batch 12 = 372 steps x 15 epochs
def c3_lr_sum(maxlr):
    o = AdamW([torch.nn.Parameter(torch.zeros(1))], lr=maxlr); s = OneCycleLR(o, max_lr=maxlr, epochs=15, steps_per_epoch=372, pct_start=0.2, anneal_strategy='cos', div_factor=25.0, final_div_factor=1e4)
    tot = 0.0
    for _ in range(steps): tot += o.param_groups[0]['lr']; o.step(); s.step()
    return tot
print(f'upper bound on |movement| of any weight over the full schedule (sum of learning rates): circuit lr 5e-6 -> {c3_lr_sum(5e-6):.3f} | core lr 2e-4 -> {c3_lr_sum(2e-4):.3f}  (Adam moves a weight by at most about its lr per step)')
RES = {'drift': {}, 'jac': {}}
def c3_drift(tag, seed, final, init):
    rows = []
    for br in ('c','d'):
        f, i0 = final[br], init[br]; d = f - i0
        rows.append({'rms_init': float(i0.pow(2).mean().sqrt()), 'rms_final': float(f.pow(2).mean().sqrt()), 'rel_drift': float(d.norm()/i0.norm()),
                     'max_abs_drift': float(d.abs().max()), 'corr': float(np.corrcoef(i0.flatten().numpy(), f.flatten().numpy())[0,1])})
    r = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}; RES['drift'][tag] = r
    print(f'{tag:7s} seed {seed}: init rms {r["rms_init"]:.3f} | final rms {r["rms_final"]:.3f} | ||drift||/||init|| {r["rel_drift"]:.3f} | max |drift| {r["max_abs_drift"]:.4f} | corr(init, final) {r["corr"]:.4f}')
QM = {}                                               # tag -> function(core) for part B
for seed, tag in ((201,'Q201'), (202,'Q202')):
    sd = c3_ld(c3_find(f'qarc_s{seed}_best.pth'), 'model')
    torch.manual_seed(seed); np.random.seed(seed); a, b = c3_QFE(), c3_QFE()
    c3_drift(tag, seed, {'c': sd['qfe_c.qw'].float(), 'd': sd['qfe_d.qw'].float()}, {'c': a.qw.detach(), 'd': b.qw.detach()})
    QM[tag] = (sd['qfe_c.qw'].float(), sd['qfe_d.qw'].float())
so = c3_ld(c3_find('QUANTUM_ARC_v3_COMPLETE.pth'), 'model_state')
QM['Q-orig'] = (so['qfe_c.qw'].float(), so['qfe_d.qw'].float())
print(f'Q-orig  : seed not recorded, so drift cannot be measured. final rms {float(torch.cat([QM["Q-orig"][0].flatten(), QM["Q-orig"][1].flatten()]).pow(2).mean().sqrt()):.3f} (a fresh start has rms about 0.100)')
print('twin cores for contrast (all twin parameters use lr 2e-4):')
TW = {}
for seed in range(101, 106):
    sd = c3_ld(c3_find(f'twin_s{seed}_best.pth'), 'model')
    torch.manual_seed(seed); np.random.seed(seed); a, b = c3_TQFE(), c3_TQFE()
    fin = {br: torch.cat([sd[f'qfe_{br}.core.f.{k}.{p}'].flatten().float() for k in (0,2) for p in ('weight','bias')]) for br in ('c','d')}
    ini = {'c': torch.cat([p.detach().flatten() for p in a.core.parameters()]), 'd': torch.cat([p.detach().flatten() for p in b.core.parameters()])}
    c3_drift(f'T{seed}', seed, fin, ini)
    TW[f'T{seed}'] = {br: {f'{k}.{p}': sd[f'qfe_{br}.core.f.{k}.{p}'].float() for k in (0,2) for p in ('weight','bias')} for br in ('c','d')}

# ---- B) sensitivity of the core block ----
print('\n==== B) CORE SENSITIVITY  J = d core(x)/dx  over the bottleneck (mean over samples and both branches) ====')
print('fro = Frobenius norm of J, spec = largest singular value, out_std = spread of the 10 core outputs across inputs.  wide: x uniform in [-1,1]^10, narrow: 0.3x that.')
def c3_row(tag, stats):
    RES['jac'][tag] = stats
    print(f'{tag:9s} wide: fro {stats["wide"]["fro"]:.3f} spec {stats["wide"]["spec"]:.3f} out_std {stats["wide"]["out_std"]:.3f} | narrow: fro {stats["narrow"]["fro"]:.3f} spec {stats["narrow"]["spec"]:.3f} out_std {stats["narrow"]["out_std"]:.3f}')
def c3_avg(lst): return {r: {k: float(np.mean([s[r][k] for s in lst])) for k in lst[0][r]} for r in lst[0]}
for tag, (wc, wd) in QM.items():
    c3_row(tag, c3_avg([c3_core_stats(lambda X, w=w: c3_circuit(X, w)) for w in (wc, wd)]))
refs = []
for s in range(5):
    gg = torch.Generator().manual_seed(1000+s); w = torch.randn(NL, NQ, 3, generator=gg)*0.1
    refs.append(c3_core_stats(lambda X, w=w: c3_circuit(X, w)))
c3_row('rand-circ', c3_avg(refs))
for tag, t in TW.items():
    st = []
    for br in ('c','d'):
        p = t[br]
        st.append(c3_core_stats(lambda X, p=p: torch.tanh(torch.tanh(X @ p['0.weight'].T + p['0.bias']) @ p['2.weight'].T + p['2.bias'])))
    c3_row(tag, c3_avg(st))
refs = []
for s in range(5):
    torch.manual_seed(2000+s); core = c3_Core()
    refs.append(c3_core_stats(lambda X, core=core: core(X)))
c3_row('rand-twin', c3_avg(refs))
print('\nHow to read: rand-circ / rand-twin = an UNTRAINED core of each kind. If Q201/Q202 look like rand-circ and drift is small, the circuit acts as a near-fixed random feature map.')
os.makedirs(C3_OUT, exist_ok=True); json.dump(RES, open(f'{C3_OUT}/cell3_mechanism.json', 'w'), indent=1)
print(f'saved {C3_OUT}/cell3_mechanism.json (tiny; paste the printed output back to me)')