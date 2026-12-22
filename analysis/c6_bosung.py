"""Phan con thieu cho chuong 6: SCOPE-CRS theo quy trinh hien tai, Shapley chinh xac
cho Logistic Regression va Random Forest o lan lap 1, va MAE du bao tren don vi goc."""
import numpy as np, pandas as pd, pickle, sys, warnings, torch, torch.nn as nn, torch.optim as optim, time
from itertools import combinations
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings('ignore')
torch.set_num_threads(2)
from vinmec_data import V, FEATS, SER_B, SER_C, VDAYS
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix, brier_score_loss)
from sklearn.utils.class_weight import compute_sample_weight
from common import GRID, fit_model

R = 'results/'
SEED, N_REP, N_OUT, N_IN = 42, 10, 3, 2
n = len(V); pid = V['pid'].tolist()
y = V['y_crs'].to_numpy().astype(int)
X = V[FEATS].to_numpy(float)

# ===================== 1. SCOPE-CRS theo quy trinh hien tai =====================
Xr = np.full((n, len(VDAYS), 2), np.nan)
for i, k in enumerate(pid):
    for j, d in enumerate(VDAYS):
        Xr[i, j, 0] = SER_C[k][d]; Xr[i, j, 1] = SER_B[k][d]
XL = np.log1p(np.clip(Xr, 0, None)); MK = np.isfinite(XL).astype(np.float32); XF = np.nan_to_num(XL)
J30 = VDAYS.index(30)
SB = [f for f in FEATS if f != 'il6_below_lod']        # 6 bien nen cho SCOPE
TAU, TMAX = 8, 90.
TE = np.stack([[np.sin(d/(TMAX**(k/TAU))) if k % 2 == 0 else np.cos(d/(TMAX**(k/TAU)))
                for k in range(TAU)] for d in VDAYS])

class Scope(nn.Module):
    def __init__(s, din=18, dm=8, nh=2, dff=16, p=0.15):
        super().__init__(); s.proj = nn.Linear(din, dm); s.dr = nn.Dropout(p)
        s.n1 = nn.LayerNorm(dm); s.att = nn.MultiheadAttention(dm, nh, dropout=p, batch_first=True)
        s.n2 = nn.LayerNorm(dm); s.ffn = nn.Sequential(nn.Linear(dm, dff), nn.GELU(), nn.Dropout(p), nn.Linear(dff, dm))
        s.nf = nn.LayerNorm(dm)
        s.head = nn.Sequential(nn.Linear(dm, 8), nn.GELU(), nn.Dropout(p), nn.Linear(8, 2))
    def encode(s, U):
        L = U.shape[1]; cm = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)
        x = s.dr(s.proj(U)); q = s.n1(x)
        a, _ = s.att(q, q, q, attn_mask=cm, need_weights=False); x = x + s.dr(a)
        return s.nf(x + s.dr(s.ffn(s.n2(x))))
    def forward(s, U): return s.head(s.encode(U)[:, -1, :])

def Tt(a): return torch.tensor(np.asarray(a), dtype=torch.float32)
def mmse(p, t, m): return (((p-t)**2*m).sum(0)/m.sum(0).clamp(min=1.)).mean()

def stdz(tr):
    bm = V.loc[tr, SB].to_numpy(float).mean(0); bs = V.loc[tr, SB].to_numpy(float).std(0); bs[bs < 1e-8] = 1
    Bz = np.nan_to_num((V[SB].to_numpy(float)-bm)/bs)
    xm = np.array([np.nanmean(XL[tr, :, c]) for c in range(2)])
    xs = np.array([np.nanstd(XL[tr, :, c]) for c in range(2)]); xs[xs < 1e-8] = 1
    return Bz, ((XF-xm)/xs)*MK

def tok(i, Bz, Xz, j, q=False):
    if q: return np.concatenate([Bz[i], np.zeros(2), np.zeros(2), TE[j]])
    return np.concatenate([Bz[i], Xz[i, j]*MK[i, j], MK[i, j], TE[j]])

class Head(nn.Module):
    def __init__(s, dm=8, nb=6, p=0.15):
        super().__init__(); s.f = nn.Sequential(nn.Linear(dm+nb, 8), nn.GELU(), nn.Dropout(p), nn.Linear(8, 2))
    def forward(s, z): return s.f(z)

def run_scope_crs():
    oof = np.full((N_REP, n), np.nan); t0 = time.time()
    for r in range(N_REP):
        for tri, tei in StratifiedKFold(N_OUT, shuffle=True, random_state=SEED+r).split(np.zeros(n), y):
            Bz, Xz = stdz(tri)
            # giai doan 1: hoc du bao moc ke tiep tren chuoi D0-D30
            torch.manual_seed(SEED+100*r); m = Scope(p=0.15)
            opt = optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-2)
            grp = [(Tt(np.stack([np.stack([tok(i, Bz, Xz, j) for j in range(h)]+[tok(i, Bz, Xz, h, True)]) for i in tri])),
                    Tt(Xz[tri, h]), Tt(MK[tri, h])) for h in range(1, J30+1)]
            for ep in range(35):
                m.train(); opt.zero_grad()
                (sum(mmse(m(U), T_, M_) for U, T_, M_ in grp)/len(grp)).backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            # giai doan 2: dong bang encoder, hoc lop phan loai tren token D0 ghep bien nen
            m.eval()
            def z_of(ix):
                U = Tt(np.stack([np.stack([tok(i, Bz, Xz, 0)]) for i in ix]))
                with torch.no_grad(): return m.encode(U)[:, -1, :].numpy()
            Ztr = np.hstack([z_of(tri), Bz[tri]]); Zte = np.hstack([z_of(tei), Bz[tei]])
            torch.manual_seed(SEED+100*r+7); hd = Head(); ho = optim.Adam(hd.parameters(), lr=5e-3, weight_decay=1e-2)
            w = compute_sample_weight('balanced', y[tri])
            Zt, yt, wt = Tt(Ztr), torch.tensor(y[tri]), Tt(w)
            for ep in range(200):
                hd.train(); ho.zero_grad()
                lo = nn.functional.cross_entropy(hd(Zt), yt, reduction='none')
                (lo*wt).mean().backward(); ho.step()
            hd.eval()
            with torch.no_grad():
                oof[r, tei] = torch.softmax(hd(Tt(Zte)), 1)[:, 1].numpy()
        print(f'  SCOPE-CRS lan lap {r+1}/{N_REP} ({time.time()-t0:.0f}s)', flush=True)
    return oof

def ci_pool(yv, mat, B=2000, seed=7):
    rng = np.random.default_rng(seed)
    i0, i1 = np.flatnonzero(yv == 0), np.flatnonzero(yv == 1); nrep = mat.shape[0]; out = []
    for _ in range(B):
        s = np.concatenate([rng.choice(i0, len(i0), True), rng.choice(i1, len(i1), True)])
        if len(set(yv[s])) < 2: continue
        out.append(roc_auc_score(np.tile(yv[s], nrep), mat[:, s].ravel()))
    lo, hi = np.percentile(out, [2.5, 97.5]); return f'[{lo:.3f}–{hi:.3f}]'

def metrics(nm, yv, mat):
    P = mat.ravel(); Y = np.tile(yv, mat.shape[0]); yp = (P >= .5).astype(int)
    cm = confusion_matrix(Y, yp, labels=[0, 1])
    return {'Mô hình': nm, 'Accuracy': round(accuracy_score(Y, yp), 3),
            'Precision': round(precision_score(Y, yp, zero_division=0), 3),
            'Recall': round(recall_score(Y, yp, zero_division=0), 3),
            'Macro F1': round(f1_score(Y, yp, average='macro', zero_division=0), 3),
            'F1 CRS': round(f1_score(Y, yp, zero_division=0), 3),
            'ROC-AUC': round(roc_auc_score(Y, P), 3),
            'TN': cm[0, 0], 'FP': cm[0, 1], 'FN': cm[1, 0], 'TP': cm[1, 1],
            'AUC KTC95%': ci_pool(yv, mat)}

print('=== 1. SCOPE-CRS ===', flush=True)
oof_sc = run_scope_crs()
np.save(R+'vinmec_scope_crs_oof.npy', oof_sc)
pd.DataFrame([metrics('SCOPE-CRS', y, oof_sc)]).to_csv(R+'vinmec_nested_scope_crs.csv', index=False)
print(pd.DataFrame([metrics('SCOPE-CRS', y, oof_sc)]).to_string(index=False))

# ===================== 2. Shapley chinh xac, lan lap 1 =====================
GROUPS = [('Tuổi', ['age']), ('Giới tính', ['sex_male']), ('Chẩn đoán', ['diagnosis_ALL']),
          ('IL-6', ['il6_log1p', 'il6_below_lod']), ('Liều CAR-T', ['car_t_dose']),
          ('B-cell trước truyền', ['B_cell_preinfusion_log1p'])]
GI = [[FEATS.index(c) for c in cols] for _, cols in GROUPS]
GN = [g for g, _ in GROUPS]
G = len(GI)

def wbrier(a, p): return brier_score_loss(a, p, sample_weight=compute_sample_weight('balanced', a))

def shapley_rep1(nm):
    """Gia tri Shapley chinh xac theo nhom dac trung, nen la tap huan luyen cua fold."""
    phi = np.full((n, G), np.nan); phi0 = np.full(n, np.nan); fx = np.full(n, np.nan)
    r = 0
    for f, (tri, tei) in enumerate(StratifiedKFold(N_OUT, shuffle=True, random_state=SEED+r).split(X, y)):
        seed = SEED+100*r+f
        inner = list(StratifiedKFold(N_IN, shuffle=True, random_state=seed).split(X[tri], y[tri]))
        best, bp = None, np.inf
        for p in GRID[nm]:
            ip = np.full(len(tri), np.nan)
            for itr, ite in inner:
                _, _, _, pr = fit_model(nm, p, X[tri][itr], y[tri][itr], X[tri][ite], seed)
                ip[ite] = pr
            s = wbrier(y[tri], ip)
            if s < bp: bp, best = s, p
        mo, A, B_, pr = fit_model(nm, best, X[tri], y[tri], X[tei], seed)
        fx[tei] = pr
        bg = A                       # nen: tap huan luyen da xu ly
        for q, i in enumerate(tei):
            xi = B_[q]
            vals = {}
            for sz in range(G+1):
                for S in combinations(range(G), sz):
                    Z = bg.copy()
                    for gi in S:
                        for c in GI[gi]: Z[:, c] = xi[c]
                    vals[S] = mo.predict_proba(Z)[:, 1].mean()
            from math import factorial
            for gi in range(G):
                tot = 0.
                for sz in range(G):
                    for S in combinations([u for u in range(G) if u != gi], sz):
                        w = factorial(sz)*factorial(G-sz-1)/factorial(G)
                        tot += w*(vals[tuple(sorted(S+(gi,)))]-vals[tuple(sorted(S))])
                phi[i, gi] = tot
            phi0[i] = vals[()]
    return phi, phi0, fx

shp = {}
for nm in ['LogisticRegression', 'RandomForest']:
    print(f'=== 2. Shapley {nm} ===', flush=True)
    phi, phi0, fx = shapley_rep1(nm)
    err = np.abs(phi0+phi.sum(1)-fx).max()
    print(f'   sai lech cong tinh lon nhat: {err:.2e}')
    shp[nm] = dict(phi=phi, phi0=phi0, fx=fx)
pickle.dump(dict(groups=GN, pid=pid, y=y, **shp), open(R+'vinmec_shapley_rep1.pkl', 'wb'))

# ===================== 3. MAE du bao tren don vi goc =====================
fc = pd.read_csv(R+'vinmec_nested_forecast_perpatient.csv')
rows = []
for (day, ch), g in fc.groupby(['day', 'ch'], sort=False):
    t = np.expm1(g['true'].to_numpy())
    row = {'Mốc': f'D{day}', 'Kênh': ch, 'n': len(g)}
    for col, nm in [('scope', 'SCOPE'), ('locf', 'LOCF D30'), ('trend', 'Train Median Trend')]:
        pr = np.clip(np.expm1(g[col].to_numpy()), 0, None)   # nong do khong the am
        row[nm] = round(float(np.mean(np.abs(pr-t))), 1)
    rows.append(row)
raw = pd.DataFrame(rows)
raw.to_csv(R+'vinmec_nested_forecast_raw.csv', index=False)
print('\n=== 3. MAE tren don vi goc ===')
print(raw.to_string(index=False))
print('\nXONG')
