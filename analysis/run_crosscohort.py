# Re-runs the cross-cohort fits exactly as recorded, keeping per-patient probabilities.
import numpy as np, pandas as pd, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, brier_score_loss
from sklearn.utils.class_weight import compute_sample_weight

def wbrier(y,p): return brier_score_loss(y,p,sample_weight=compute_sample_weight('balanced',y))

OUTC=[('CRS \u2265 2', y_crs.astype(float)), ('Kh\u00f4ng CR 3 th\u00e1ng', y3)]
store={}; rows=[]
for onm,yall in OUTC:
    for tr_name,te_name in [('discovery','validation'),('validation','discovery')]:
        mtr=(COH==tr_name)&np.isfinite(yall); mte=(COH==te_name)&np.isfinite(yall)
        Xtr=F.loc[mtr,BASE].to_numpy(float); Xte=F.loc[mte,BASE].to_numpy(float)
        ytr=yall[mtr].astype(int); yte=yall[mte].astype(int)
        inner=list(StratifiedKFold(N_IN,shuffle=True,random_state=SEED).split(Xtr,ytr))
        for nm in MODELS:
            if nm=='Prior':
                p_te=np.full(len(yte),ytr.mean()); best='\u2014'
            else:
                best,bp=None,np.inf
                for p in GRID[nm]:
                    ip=np.full(len(ytr),np.nan)
                    for itr,ite in inner: ip[ite]=fitpred(nm,p,Xtr[itr],ytr[itr],Xtr[ite],SEED)
                    s=wbrier(ytr,ip)
                    if s<bp: bp,best=s,p
                p_te=fitpred(nm,best,Xtr,ytr,Xte,SEED)
            store[(onm,tr_name,nm)]=(yte.copy(), p_te.copy())
            yp=(p_te>=.5).astype(int)
            rows.append({'K\u1ebft c\u1ee5c':onm,'Hu\u1ea5n luy\u1ec7n':tr_name,'Ki\u1ec3m tra':te_name,
                'n test':len(yte),'M\u00f4 h\u00ecnh':nm,
                'Accuracy':round(accuracy_score(yte,yp),3),
                'Macro F1':round(f1_score(yte,yp,average='macro',zero_division=0),3),
                'ROC-AUC':round(roc_auc_score(yte,p_te),3) if len(set(yte))>1 else np.nan})
new=pd.DataFrame(rows)
pickle.dump(store, open(R+'cross_preds.pkl','wb'))

# verify against the recorded table
old=pd.read_csv(R+'viec3_kiem_dinh_cheo_cohort.csv')
old=old[old['K\u1ebft c\u1ee5c'].isin(['CRS \u2265 2','Kh\u00f4ng CR 3 th\u00e1ng'])]
k=['K\u1ebft c\u1ee5c','Hu\u1ea5n luy\u1ec7n','M\u00f4 h\u00ecnh']
cmp=new.merge(old[k+['Accuracy','Macro F1','ROC-AUC','n test']],on=k,suffixes=('_moi','_cu'))
bad=cmp[(cmp['ROC-AUC_moi'].fillna(-1)-cmp['ROC-AUC_cu'].fillna(-1)).abs()>1e-9]
print('so dong doi chieu:',len(cmp),'| so dong lech ROC-AUC:',len(bad))
if len(bad): print(bad.to_string(index=False))
print(new.to_string(index=False))
