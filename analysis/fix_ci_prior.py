"""Prior cung co khoang tin cay (du doan theo ty le nen cua tap huan luyen, khac nhau giua cac fold).
Tinh lai cho ca hai bo de thong nhat."""
import numpy as np, pandas as pd, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TASKS, MODELS, R
from sklearn.metrics import roc_auc_score
def ci_pool(y,mat,B=2000,seed=7):
    rng=np.random.default_rng(seed); i0,i1=np.flatnonzero(y==0),np.flatnonzero(y==1)
    nrep=mat.shape[0]; out=[]
    for _ in range(B):
        s=np.concatenate([rng.choice(i0,len(i0),True),rng.choice(i1,len(i1),True)])
        if len(set(y[s]))<2: continue
        P=mat[:,s].ravel()
        if len(set(np.round(P,12)))<2: out.append(0.5); continue
        out.append(roc_auc_score(np.tile(y[s],nrep),P))
    lo,hi=np.percentile(out,[2.5,97.5]); return f'[{lo:.3f}–{hi:.3f}]'
pi=MODELS.index('Prior')
z=np.load(R+'ckpt_rerun_grid2.npz',allow_pickle=True)
tb=pd.read_csv(R+'viec1_rerun_luoi_moi.csv'); TK=list(tb['Bài toán'].unique())
for k,ti in (('crs',0),('r3a',1),('r3b',2)):
    y=TASKS[k]['y']
    tb.loc[(tb['Bài toán']==TK[ti])&(tb['Mô hình']=='Prior'),'AUC KTC95%']=ci_pool(y,z['o'+TASKS[k]['key']][pi])
tb.to_csv(R+'viec1_rerun_luoi_moi.csv',index=False)
S1=pickle.load(open(R+'vinmec_store.pkl','rb'))
v1=pd.read_csv(R+'vinmec_nested_crs.csv')
v1.loc[v1['Mô hình']=='Prior','AUC KTC95%']=ci_pool(S1['y'],S1['oof'][pi])
v1.to_csv(R+'vinmec_nested_crs.csv',index=False)
S3=pickle.load(open(R+'vinmec_nested_store.pkl','rb'))
v3=pd.read_csv(R+'vinmec_nested_response.csv')
v3.loc[v3['Mô hình']=='Prior','AUC KTC95%']=ci_pool(S3['y3'],S3['oof3'][pi])
v3.to_csv(R+'vinmec_nested_response.csv',index=False)
print('Prior · Vinmec bai 1 :',v1.loc[v1['Mô hình']=='Prior','AUC KTC95%'].iloc[0])
print('Prior · Vinmec bai 3 :',v3.loc[v3['Mô hình']=='Prior','AUC KTC95%'].iloc[0])
print(tb[tb['Mô hình']=='Prior'][['Bài toán','ROC-AUC','AUC KTC95%']].head(3).to_string(index=False))
