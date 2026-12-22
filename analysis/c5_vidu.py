"""Dump moi con so can cho vi du tinh tay o muc 5.3.3, theo dung quy trinh dang chay."""
import numpy as np, pandas as pd, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vinmec_data import V, FEATS, VN_V
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import brier_score_loss, roc_auc_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from common import GRID, fit_model, prep, build

SEED, N_REP, N_OUT, N_IN = 42, 10, 3, 2
X = V[FEATS].to_numpy(float); y = V['y_crs'].to_numpy().astype(int)
pid = V['pid'].tolist(); n = len(y)
def wbrier(a, p): return brier_score_loss(a, p, sample_weight=compute_sample_weight('balanced', a))
def vn(x, nd=4): return f'{x:.{nd}f}'.replace('.', ',')

r, nm = 0, 'LogisticRegression'
folds = list(StratifiedKFold(N_OUT, shuffle=True, random_state=SEED+r).split(X, y))
tri, tei = folds[0]
seed = SEED+100*r+0

print('### BUOC 1: chia nhom')
print('  tap kiem tra  :', [pid[i] for i in tei], '| khong CRS:', [pid[i] for i in tei if y[i] == 0])
print('  tap huan luyen:', [pid[i] for i in tri], '| khong CRS:', [pid[i] for i in tri if y[i] == 0])
N = len(tri); n1 = int(y[tri].sum()); n0 = N-n1
print(f'\n### BUOC 2: trong so lop | N={N} n1={n1} n0={n0}')
print(f'  w1 = {N}/(2*{n1}) = {vn(N/(2*n1))}   w0 = {N}/(2*{n0}) = {vn(N/(2*n0))}')

inner = list(StratifiedKFold(N_IN, shuffle=True, random_state=seed).split(X[tri], y[tri]))
print('\n### BUOC 3: vong trong')
for h, (itr, ite) in enumerate(inner):
    print(f'  nua {"AB"[h]}:', [pid[tri[i]] for i in ite])
tab = {}
for p in GRID[nm]:
    ip = np.full(len(tri), np.nan)
    for itr, ite in inner:
        ip[ite] = fit_model(nm, p, X[tri][itr], y[tri][itr], X[tri][ite], seed)[3]
    tab[p['C']] = ip
Cs = sorted(tab)
print('\n  Nguoi | y |   w   |'+''.join(f'  C={c:<6}' for c in Cs))
W = {1: N/(2*n1), 0: N/(2*n0)}
for q, i in enumerate(tri):
    print(f'  {pid[i]:5s} | {y[i]} | {vn(W[y[i]],3):5s} |'+''.join(f'  {vn(tab[c][q]):8s}' for c in Cs))
print()
for c in Cs:
    s1 = float(((tab[c][y[tri] == 1]-1)**2).sum()); s0 = float((tab[c][y[tri] == 0]**2).sum())
    b = (W[1]*s1+W[0]*s0)/(W[1]*n1+W[0]*n0)
    print(f'  C={c:<6} tong SE lop1={vn(s1)}  lop0={vn(s0)}  Brier_w={vn(b)}  (kiem tra {vn(wbrier(y[tri],tab[c]))})')
best = min(Cs, key=lambda c: wbrier(y[tri], tab[c]))
print(f'  -> chon C = {best}')

print('\n### BUOC 4: hoc lai tren ca tap huan luyen')
A, B_ = prep(X[tri], X[tei], True)
Araw = X[tri]
for j, f in enumerate(FEATS):
    mu, sd = np.nanmean(Araw[:, j]), np.nanstd(Araw[:, j])
    print(f'  {VN_V[f]:28s} mu={vn(mu)}  s={vn(sd)}')
mo, A2, B2, pr = fit_model(nm, {'C': best}, X[tri], y[tri], X[tei], seed)
print('\n  he so (tren thang da chuan hoa):')
for f, c in zip(FEATS, mo.coef_[0]): print(f'    {VN_V[f]:28s} {vn(c)}')
print(f'    {"he so chan":28s} {vn(mo.intercept_[0])}')

print('\n### BUOC 5-6: du doan tap kiem tra')
for q, i in enumerate(tei):
    z = float(np.dot(B2[q], mo.coef_[0])+mo.intercept_[0])
    print(f'  {pid[i]:5s} y={y[i]}  z={vn(z)}  p={vn(pr[q])}')

print('\n### BUOC 7: gop 10 lan lap')
import pickle
st = pickle.load(open('results/vinmec_store.pkl', 'rb'))
oof = st['oof'][0]                       # Logistic Regression
P = oof.ravel(); Y = np.tile(y, N_REP)
yp = (P >= .5).astype(int); cm = confusion_matrix(Y, yp, labels=[0, 1])
TN, FP, FN, TP = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
print(f'  TP={TP} FN={FN} FP={FP} TN={TN}')
acc = (TP+TN)/160; prec = TP/(TP+FP); rec = TP/(TP+FN)
f1p = 2*prec*rec/(prec+rec); f10 = 2*TN/(2*TN+FN+FP)
print(f'  Accuracy={vn(acc)} Precision={vn(prec)} Recall={vn(rec)}')
print(f'  F1 CRS={vn(f1p)}  F1_0={vn(f10)}  MacroF1={vn((f1p+f10)/2)}')
p1 = P[Y == 1]; p0 = P[Y == 0]
gt = int((p1[:, None] > p0[None, :]).sum()); eq = int((p1[:, None] == p0[None, :]).sum())
print(f'  cap = {len(p1)}x{len(p0)} = {len(p1)*len(p0)} | lon hon {gt} | bang {eq}')
print(f'  ROC-AUC = ({gt} + {eq}/2)/{len(p1)*len(p0)} = {vn((gt+eq/2)/(len(p1)*len(p0)))}'
      f'  (kiem tra {vn(roc_auc_score(Y,P))})')
