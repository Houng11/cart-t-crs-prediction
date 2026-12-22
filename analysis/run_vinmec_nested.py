"""Vinmec CRS nested CV: outer stratified 3-fold x 10 repeats, inner stratified 2-fold,
inner selection by class-weighted Brier - the design the group agreed on."""
import numpy as np, pandas as pd, pickle, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')
from vinmec_data import V, FEATS, VN_V
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score, precision_score,
                             recall_score, brier_score_loss, confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight
from common import GRID, MODELS, build, prep, fit_model
import shap

SEED, N_REP, N_OUT, N_IN = 42, 10, 3, 2
X = V[FEATS].to_numpy(float); y = V['y_crs'].to_numpy()
n = len(y)
def wbrier(a,p): return brier_score_loss(a,p,sample_weight=compute_sample_weight('balanced',a))

oof = np.full((len(MODELS), N_REP, n), np.nan)
shap_oof = np.full((N_REP, n, len(FEATS)), np.nan)
vals_oof = np.full((N_REP, n, len(FEATS)), np.nan)
chosen = []
for r in range(N_REP):
    for f,(tri,tei) in enumerate(StratifiedKFold(N_OUT,shuffle=True,random_state=SEED+r).split(X,y)):
        seed = SEED+100*r+f
        inner = list(StratifiedKFold(N_IN,shuffle=True,random_state=seed).split(X[tri],y[tri]))
        for mi,nm in enumerate(MODELS):
            if nm=='Prior':
                oof[mi,r,tei] = y[tri].mean(); continue
            best,bp = None,np.inf
            for p in GRID[nm]:
                ip = np.full(len(tri),np.nan)
                for itr,ite in inner:
                    m,A,B,pr = fit_model(nm,p,X[tri][itr],y[tri][itr],X[tri][ite],seed)
                    ip[ite] = pr
                s = wbrier(y[tri],ip)
                if s<bp: bp,best = s,p
            m,A,B,pr = fit_model(nm,best,X[tri],y[tri],X[tei],seed)
            oof[mi,r,tei] = pr
            if nm=='RandomForest':
                chosen.append(str(best))
                sv = np.asarray(shap.TreeExplainer(m).shap_values(B,check_additivity=False))
                if sv.ndim==3: sv = sv[:,:,1] if sv.shape[-1]==2 else sv[...,0]
                shap_oof[r,tei,:] = sv; vals_oof[r,tei,:] = B

rows=[]
for mi,nm in enumerate(MODELS):
    P = oof[mi].ravel(); Y = np.tile(y,N_REP); yp = (P>=.5).astype(int)
    cm = confusion_matrix(Y,yp,labels=[0,1])
    rows.append({'Mô hình':nm,'Accuracy':round(accuracy_score(Y,yp),3),
        'Precision':round(precision_score(Y,yp,zero_division=0),3),
        'Recall':round(recall_score(Y,yp,zero_division=0),3),
        'Macro F1':round(f1_score(Y,yp,average='macro',zero_division=0),3),
        'F1 CRS':round(f1_score(Y,yp,zero_division=0),3),
        'ROC-AUC':round(roc_auc_score(Y,P),3),
        'TN':cm[0,0],'FP':cm[0,1],'FN':cm[1,0],'TP':cm[1,1]})
res = pd.DataFrame(rows)

def _ci_pool(yv,mat,B=2000,seed=7):
    """Bootstrap theo benh nhan: moi nguoi duoc rut mang theo toan bo du doan qua 10 lan lap."""
    rng=np.random.default_rng(seed); i0,i1=np.flatnonzero(yv==0),np.flatnonzero(yv==1)
    nrep=mat.shape[0]; o=[]
    for _ in range(B):
        s=np.concatenate([rng.choice(i0,len(i0),True),rng.choice(i1,len(i1),True)])
        if len(set(yv[s]))<2: continue
        o.append(roc_auc_score(np.tile(yv[s],nrep),mat[:,s].ravel()))
    return np.percentile(o,[2.5,97.5])
cis=[]
for mi,nm in enumerate(MODELS):
    lo,hi=_ci_pool(y,oof[mi]); cis.append(f'[{lo:.3f}–{hi:.3f}]')
res['AUC KTC95%']=cis
res.to_csv('results/vinmec_nested_crs.csv',index=False)
pickle.dump(dict(oof=oof,y=y,shap=np.nanmean(shap_oof,0),vals=np.nanmean(vals_oof,0),
                 feats=FEATS,chosen=chosen),open('results/vinmec_store.pkl','wb'))
print('=== VINMEC — CRS >= 1 | n = 16 (13 duong / 3 am) | nested CV 3 fold ngoai x 10 lan lap, 2 fold trong ===')
print(res.drop(columns=['TN','FP','FN','TP']).to_string(index=False))
print('\nMa tran nham lan (gop 160 du doan):')
print(res[['Mô hình','TN','FP','FN','TP']].to_string(index=False))
print('\nCau hinh RF duoc chon:',pd.Series(chosen).value_counts().to_dict())
imp=np.abs(np.nanmean(shap_oof,0)).mean(0)
print('\n|SHAP| trung binh:')
for i in np.argsort(-imp): print(f'   {VN_V[FEATS[i]]:28s} {imp[i]:.4f}')
