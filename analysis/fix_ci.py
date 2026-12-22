"""Tinh lai khoang tin cay cho cac bang nested CV: bootstrap rut o muc benh nhan,
moi benh nhan mang theo ca 10 du doan, tinh AUC tren tap gop - dung co so voi AUC in trong bang."""
import numpy as np, pandas as pd, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TASKS, MODELS, R
from sklearn.metrics import roc_auc_score

def ci_pool(y, mat, B=2000, seed=7):
    """mat: (so lan lap, so benh nhan) xac suat ngoai fold."""
    rng=np.random.default_rng(seed)
    i0,i1=np.flatnonzero(y==0),np.flatnonzero(y==1); nrep=mat.shape[0]; out=[]
    for _ in range(B):
        s=np.concatenate([rng.choice(i0,len(i0),True),rng.choice(i1,len(i1),True)])
        if len(set(y[s]))<2: continue
        out.append(roc_auc_score(np.tile(y[s],nrep), mat[:,s].ravel()))
    lo,hi=np.percentile(out,[2.5,97.5]); return f'[{lo:.3f}–{hi:.3f}]'

# ---------- 1. Stanford nested (bang 1, 3a, 3b) ----------
z=np.load(R+'ckpt_rerun_grid2.npz',allow_pickle=True)
tb=pd.read_csv(R+'viec1_rerun_luoi_moi.csv'); TK=list(tb['Bài toán'].unique())
for k,ti in (('crs',0),('r3a',1),('r3b',2)):
    y=TASKS[k]['y']; o=z['o'+TASKS[k]['key']]
    for mi,nm in enumerate(MODELS):
        if nm=='Prior': continue
        m=(tb['Bài toán']==TK[ti])&(tb['Mô hình']==nm)
        tb.loc[m,'AUC KTC95%']=ci_pool(y,o[mi])
tb.to_csv(R+'viec1_rerun_luoi_moi.csv',index=False)
print('da cap nhat viec1_rerun_luoi_moi.csv')

# ---------- 2. SCOPE nested Stanford ----------
sc=pd.read_csv(R+'scope_thongnhat_ketqua.csv')
osc=np.load(R+'oof_scope_thongnhat.npy')
m=sc['Phép thử'].astype(str).str.startswith('Nested')
sc.loc[m,'AUC KTC95%']=ci_pool(TASKS['r3b']['y'],osc)
sc.to_csv(R+'scope_thongnhat_ketqua.csv',index=False)
print('da cap nhat scope_thongnhat_ketqua.csv (dong nested)')

# ---------- 3. Vinmec bai 1 ----------
S1=pickle.load(open(R+'vinmec_store.pkl','rb')); y1=S1['y']; o1=S1['oof']
v1=pd.read_csv(R+'vinmec_nested_crs.csv')
for mi,nm in enumerate(MODELS):
    if nm=='Prior': continue
    v1.loc[v1['Mô hình']==nm,'AUC KTC95%']=ci_pool(y1,o1[mi])
v1.to_csv(R+'vinmec_nested_crs.csv',index=False)
print('da cap nhat vinmec_nested_crs.csv')

# ---------- 4. Vinmec bai 3 + them dong SCOPE ----------
S3=pickle.load(open(R+'vinmec_nested_store.pkl','rb')); y3=S3['y3']; o3=S3['oof3']
v3=pd.read_csv(R+'vinmec_nested_response.csv')
for mi,nm in enumerate(MODELS):
    if nm=='Prior': continue
    v3.loc[v3['Mô hình']==nm,'AUC KTC95%']=ci_pool(y3,o3[mi])
osr=np.load(R+'vinmec_scope_resp_oof.npy')
srow=pd.read_csv(R+'vinmec_nested_scope_resp.csv').iloc[0].to_dict()
srow['AUC KTC95%']=ci_pool(y3,osr)
i=v3.index[v3['Mô hình']=='Prior'][0]
v3=pd.concat([v3.loc[:i-1],pd.DataFrame([srow])[v3.columns],v3.loc[i:]],ignore_index=True)
v3.to_csv(R+'vinmec_nested_response.csv',index=False)
print('da cap nhat vinmec_nested_response.csv va them dong SCOPE\n')

for lab,d,c in (('VINMEC bai 1 (CRS)',v1,'F1 CRS'),('VINMEC bai 3 (dap ung)',v3,'F1 lớp 1')):
    print('===',lab,'==='); print(d[['Mô hình','Accuracy','Macro F1','ROC-AUC','AUC KTC95%']].to_string(index=False)); print()
print('=== STANFORD nested ===')
print(tb[['Bài toán','Mô hình','ROC-AUC','AUC KTC95%']].head(15).to_string(index=False))
print('\n=== SCOPE ==='); print(sc[['Phép thử','ROC-AUC','AUC KTC95%']].to_string(index=False))
