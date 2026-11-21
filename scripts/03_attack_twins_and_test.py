# ================================================================
# PAPER 2 - STEP 4: SAME CORRECTED PGD ON THE 5 CLASSICAL TWINS + FORMAL TEST vs QUANTUM
# Needs: twin checkpoints (twin_s*_best.pth), quantum attack files (audit2/pgd_*.npz),
#        the same MILK10k inputs. Resumable. GPU T4. ~15-30 min.
# ================================================================
import os, sys, json, time, glob, warnings
warnings.filterwarnings('ignore')
SMOKE = bool(int(os.environ.get('AUDIT_SMOKE', '0')))
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = 64 if SMOKE else 224
N_EVAL   = 12 if SMOKE else 200            # same first-200 validation lesions as the quantum audit
BATCH    = 4 if SMOKE else 8
EPS_PIX  = [2/255, 4/255, 8/255]
STEPS    = 3 if SMOKE else 20
ATTACKS  = ['bce', 'margin']
SEEDS    = [101, 102] if SMOKE else [101, 102, 103, 104, 105]
BOOT_B   = 200 if SMOKE else 2000
OUT      = '/tmp/twin_attack_smoke' if SMOKE else '/kaggle/working/twin_attack'
os.makedirs(OUT, exist_ok=True); RES = f'{OUT}/results.jsonl'
T0 = time.time(); TIME_LIMIT_MIN = 170
CLASSES = ['AKIEC','BCC','BEN_OTH','BKL','DF','INF','MAL_OTH','MEL','NV','SCCKA','VASC']
MONET_FEATURES = ['MONET_ulceration_crust','MONET_hair','MONET_vasculature_vessels','MONET_erythema','MONET_pigmented',
    'MONET_gel_water_drop_fluid_dermoscopy_liquid','MONET_skin_markings_pen_ink_purple_pen']
MEAN = torch.tensor([0.485,0.456,0.406], device=device).view(1,3,1,1)
STD  = torch.tensor([0.229,0.224,0.225], device=device).view(1,3,1,1)

def find_dir(cands):
    for c in cands:
        hits = glob.glob(c, recursive=True)
        if hits: return hits
    return []
if SMOKE:
    QUANT_DIR, TWIN_DIR = '/tmp/audit2_smoke', '/tmp/twin_smoke'
else:
    QUANT_DIR = '/kaggle/working/audit2'
    if not glob.glob(QUANT_DIR + '/pgd_*.npz'):
        h = glob.glob('/kaggle/input/datasets/cvaravinda/paper2-all-results/**/pgd_bce_2.npz', recursive=True)
        QUANT_DIR = os.path.dirname(h[0]) if h else QUANT_DIR
    TWIN_DIR = '/kaggle/working/twin'
    if not glob.glob(TWIN_DIR + '/twin_s*_best.pth'):
        h = glob.glob('/kaggle/input/datasets/cvaravinda/twin-results/**/twin_s101_best.pth', recursive=True)
        TWIN_DIR = os.path.dirname(h[0]) if h else TWIN_DIR
print('quantum attack files:', QUANT_DIR, len(glob.glob(QUANT_DIR + '/pgd_*.npz')),
      '| twin checkpoints:', TWIN_DIR, len(glob.glob(TWIN_DIR + '/twin_s*_best.pth')))

# ---------------- twin model (same as Step 3) ----------------
class ClassicalCore(nn.Module):
    def __init__(s):
        super().__init__(); s.f = nn.Sequential(nn.Linear(10,7), nn.Tanh(), nn.Linear(7,10), nn.Tanh())
    def forward(s, q): return s.f(q)
class QFE(nn.Module):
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
class TwinARC(nn.Module):
    def __init__(self):
        super().__init__()
        self.qfe_c = QFE(); self.qfe_d = QFE(); self.acrm = ACRM()
    def forward(self, ci, di, mo):
        co = self.acrm(self.qfe_c(ci), self.qfe_d(di), mo)
        do = self.acrm(self.qfe_d(di), self.qfe_c(ci), mo)
        return co, do
def fwd(m, ci, di, mo): return m((ci-MEAN)/STD, (di-MEAN)/STD, mo)[0]['diagnosis']

# ---------------- data: identical first-200 validation lesions ----------------
if SMOKE:
    g = torch.Generator().manual_seed(0)
    CI = torch.rand(N_EVAL,3,IMG_SIZE,IMG_SIZE,generator=g); DI = torch.rand(N_EVAL,3,IMG_SIZE,IMG_SIZE,generator=g)
    MO = torch.rand(N_EVAL,7,generator=g); LB = torch.zeros(N_EVAL,11); LB[torch.arange(N_EVAL), torch.arange(N_EVAL)%11] = 1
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
        except Exception: return torch.zeros(3, IMG_SIZE, IMG_SIZE)
    CI=[];DI=[];MO=[];LB=[]
    for lid, d in sub.groupby('lesion_id', sort=False):
        cl = d[d['image_type']=='clinical: close-up']; dm = d[d['image_type']=='dermoscopic']
        CI.append(load_img(cl['image_path'].values[0]) if len(cl) else torch.zeros(3,IMG_SIZE,IMG_SIZE))
        DI.append(load_img(dm['image_path'].values[0]) if len(dm) else torch.zeros(3,IMG_SIZE,IMG_SIZE))
        MO.append(torch.tensor(d[MONET_FEATURES].mean().values.astype(np.float32)))
        LB.append(torch.tensor(d[CLASSES].iloc[0].values.astype(np.float32)))
    CI=torch.stack(CI); DI=torch.stack(DI); MO=torch.stack(MO); LB=torch.stack(LB)
Y = LB.numpy()
print(f'data: {len(CI)} lesions | classes present: {int((LB.sum(0)>0).sum())}/11')

def macro_auroc(y, p):
    a = [roc_auc_score(y[:,c], p[:,c]) for c in range(y.shape[1]) if y[:,c].sum() > 0 and (1-y[:,c]).sum() > 0]
    return float(np.mean(a)) if a else float('nan')
def batches():
    for i in range(0, len(CI), BATCH):
        s = slice(i, i+BATCH); yield CI[s].to(device), DI[s].to(device), MO[s].to(device), LB[s].to(device)
@torch.no_grad()
def predict(m, ci_all=None, di_all=None):
    out = []
    for i in range(0, len(CI), BATCH):
        s = slice(i, i+BATCH)
        c = (CI if ci_all is None else ci_all)[s].to(device); d = (DI if di_all is None else di_all)[s].to(device)
        out.append(fwd(m, c, d, MO[s].to(device)).cpu())
    return torch.cat(out).numpy()
def per_sample_loss(p, y, kind):
    p = p.clamp(1e-6, 1-1e-6); z = torch.log(p/(1-p))
    if kind == 'bce': return F.binary_cross_entropy_with_logits(z, y, reduction='none').sum(1)
    t = y.argmax(1); zt = z.gather(1, t[:,None]).squeeze(1)
    zo = z.masked_fill(F.one_hot(t, z.shape[1]).bool(), -1e9).max(1).values
    return zo - zt
def pgd(m, ci, di, mo, y, eps, kind):
    a = eps/4
    xc = (ci + torch.empty_like(ci).uniform_(-eps, eps)).clamp(0,1); xd = (di + torch.empty_like(di).uniform_(-eps, eps)).clamp(0,1)
    best_c, best_d = xc.clone(), xd.clone(); best_l = torch.full((ci.shape[0],), -1e9, device=ci.device)
    for _ in range(STEPS):
        xc.requires_grad_(True); xd.requires_grad_(True)
        with torch.backends.cudnn.flags(enabled=False):
            l = per_sample_loss(fwd(m, xc, xd, mo), y, kind)
            g_c, g_d = torch.autograd.grad(l.sum(), [xc, xd])
        with torch.no_grad():
            up = l > best_l; best_l = torch.where(up, l, best_l); best_c[up] = xc[up]; best_d[up] = xd[up]
            xc = torch.min(torch.max(xc + a*g_c.sign(), ci-eps), ci+eps).clamp(0,1).detach()
            xd = torch.min(torch.max(xd + a*g_d.sign(), di-eps), di+eps).clamp(0,1).detach()
    with torch.no_grad():
        l = per_sample_loss(fwd(m, xc, xd, mo), y, kind); up = l > best_l; best_c[up] = xc[up]; best_d[up] = xd[up]
    return best_c.detach(), best_d.detach()

def done_jobs():
    return {json.loads(l)['job'] for l in open(RES) if l.strip()} if os.path.exists(RES) else set()
def log(rec):
    with open(RES, 'a') as f: f.write(json.dumps(rec) + '\n')
done = done_jobs(); stopped = False

# ---------------- attack every twin ----------------
for seed in SEEDS:
    ck = f'{TWIN_DIR}/twin_s{seed}_best.pth'
    if not os.path.exists(ck): print('missing', ck); continue
    model = TwinARC().to(device); model.load_state_dict(torch.load(ck, map_location=device, weights_only=False)['model'])
    model.eval()
    for p_ in model.parameters(): p_.requires_grad_(False)
    p_clean = predict(model)
    if f'blank_s{seed}' not in done:       # images destroyed entirely: MONET-only behaviour of this model
        gray = torch.full_like(CI, 0.5)
        log({'job': f'blank_s{seed}', 'seed': seed, 'clean_auroc': macro_auroc(Y, p_clean),
             'images_blanked_auroc': macro_auroc(Y, predict(model, gray, gray))})
    for eps in EPS_PIX:
        for kind in ATTACKS:
            job = f'twin_s{seed}_{kind}_{round(eps*255)}'
            if job in done: continue
            if (time.time()-T0)/60 > TIME_LIMIT_MIN:
                print('TIME LIMIT reached - run this cell again to resume.'); stopped = True; break
            adv = []
            for ci, di, mo, y in batches():
                xc, xd = pgd(model, ci, di, mo, y, eps, kind)
                with torch.no_grad(): adv.append(fwd(model, xc, xd, mo).cpu())
            pa = torch.cat(adv).numpy()
            np.savez_compressed(f'{OUT}/{job}.npz', y=Y, clean=p_clean, adv=pa)
            log({'job': job, 'seed': seed, 'eps_255': round(eps*255), 'attack': kind, 'clean_auroc': macro_auroc(Y, p_clean),
                 'adv_auroc': macro_auroc(Y, pa), 'flip_rate': float((p_clean.argmax(1) != pa.argmax(1)).mean()),
                 'top1_clean': float((p_clean.argmax(1) == Y.argmax(1)).mean()), 'top1_adv': float((pa.argmax(1) == Y.argmax(1)).mean())})
        if stopped: break
    print(f'seed {seed} ->', [r for r in open(RES).read().splitlines() if f'"twin_s{seed}_' in r][-1][:200])
    if stopped: break

# ---------------- pre-specified test: quantum vs twins (H2) ----------------
def worst_drop(y, cl, advs): return max(macro_auroc(y, cl) - macro_auroc(y, a) for a in advs)
rng = np.random.default_rng(0)
print('\n==== QUANTUM vs 5 TWINS (worst of BCE/margin; AUROC drop; lesion-bootstrap of quantum - mean twin) ====')
verdicts = []
for e in sorted({round(x*255) for x in EPS_PIX}):
    qf = [f'{QUANT_DIR}/pgd_{k}_{e}.npz' for k in ATTACKS]
    if not all(os.path.exists(f) for f in qf): print('quantum files missing for eps', e); continue
    qn = [np.load(f) for f in qf]; qcl = qn[0]['clean']; qadv = [z['adv'] for z in qn]
    tw = []
    for s in SEEDS:
        fs = [f'{OUT}/twin_s{s}_{k}_{e}.npz' for k in ATTACKS]
        if all(os.path.exists(f) for f in fs):
            z = [np.load(f) for f in fs]; tw.append((z[0]['clean'], [a['adv'] for a in z]))
    if not tw: continue
    dq = worst_drop(Y, qcl, qadv); dt = np.array([worst_drop(Y, c, a) for c, a in tw])
    diffs = []
    for _ in range(BOOT_B):
        i = rng.integers(0, len(Y), len(Y))
        if (Y[i].sum(0) > 0).sum() < 3: continue
        q = worst_drop(Y[i], qcl[i], [a[i] for a in qadv])
        t = np.mean([worst_drop(Y[i], c[i], [a_[i] for a_ in a]) for c, a in tw]); diffs.append(q - t)
    lo, hi = np.percentile(diffs, [2.5, 97.5]); sd = dt.std(ddof=1) if len(dt) > 1 else float('nan')
    adv_rule = (dq < dt.mean() - 2*sd) and (hi < 0)
    verdicts.append((e, adv_rule))
    print(f'eps={e}/255 | quantum drop {dq:.4f} | twin drops mean {dt.mean():.4f} sd {sd:.4f} {np.round(dt,4).tolist()} | '
          f'quantum - twin mean {dq-dt.mean():+.4f} [95% CI {lo:+.4f}, {hi:+.4f}] | quantum advantage by pre-set rule: {adv_rule}')
bl = [json.loads(l) for l in open(RES) if l.strip() and '"blank_s' in l]
if bl: print('\nimages blanked -> twin AUROC (MONET-only behaviour):', [round(r['images_blanked_auroc'], 4) for r in bl],
              '| clean:', [round(r['clean_auroc'], 4) for r in bl])
print('\nRULE (fixed before running): advantage only if quantum drop < twin mean - 2 SD AND the bootstrap CI of the difference is entirely below 0.')
if not SMOKE and not stopped:
    import shutil; shutil.make_archive('/kaggle/working/twin_attack_results', 'zip', OUT)
    print('zip MB:', round(os.path.getsize('/kaggle/working/twin_attack_results.zip')/1e6, 1), '-> download, upload as a dataset, paste the path.')
print('minutes used:', round((time.time()-T0)/60, 1))
