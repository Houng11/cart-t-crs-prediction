"""SCOPE lam bo phan loai cho bai 3 Vinmec (khong dat CR tai D90), nested CV 3x10.
Cach lam giong ben Stanford: hoc chuoi truoc, lay bieu dien token cuoi, ghep bien nen, dua vao Logistic Regression.
Khac mot diem: khong do luoi drop/wd ben trong, vi 16 benh nhan chia tiep thi tap huan luyen con qua nho.
Dung dung cau hinh SCOPE da dung cho bai 2 cua Vinmec (dropout 0.15, weight decay 1e-2)."""
import numpy as np, pandas as pd, pickle, sys, warnings, torch, torch.nn as nn, torch.optim as optim, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings('ignore')
torch.set_num_threads(2)
from vinmec_data import V, FEATS, SER_B, SER_C, VDAYS
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix)
R='results/'; SEED,N_REP,N_OUT=42,10,3
n=len(V); pid=V['pid'].tolist()
Xr=np.full((n,len(VDAYS),2),np.nan)
for i,k in enumerate(pid):
    for j,d in enumerate(VDAYS): Xr[i,j,0]=SER_C[k][d]; Xr[i,j,1]=SER_B[k][d]
XL=np.log1p(np.clip(Xr,0,None)); MK=np.isfinite(XL).astype(np.float32); XF=np.nan_to_num(XL)
J60=VDAYS.index(60); SB=[f for f in FEATS if f!='il6_below_lod']
TAU=8; TMAX=90.
TE=np.stack([[np.sin(d/(TMAX**(k/TAU))) if k%2==0 else np.cos(d/(TMAX**(k/TAU))) for k in range(TAU)] for d in VDAYS])
class Scope(nn.Module):
    def __init__(s,din=18,dm=8,nh=2,dff=16,p=0.15):
        super().__init__(); s.proj=nn.Linear(din,dm); s.dr=nn.Dropout(p)
        s.n1=nn.LayerNorm(dm); s.att=nn.MultiheadAttention(dm,nh,dropout=p,batch_first=True)
        s.n2=nn.LayerNorm(dm); s.ffn=nn.Sequential(nn.Linear(dm,dff),nn.GELU(),nn.Dropout(p),nn.Linear(dff,dm))
        s.nf=nn.LayerNorm(dm); s.head=nn.Sequential(nn.Linear(dm,8),nn.GELU(),nn.Dropout(p),nn.Linear(8,2))
    def encode(s,U):
        L=U.shape[1]; cm=torch.triu(torch.ones(L,L,dtype=torch.bool),1)
        x=s.dr(s.proj(U)); q=s.n1(x)
        a,_=s.att(q,q,q,attn_mask=cm,need_weights=False); x=x+s.dr(a)
        return s.nf(x+s.dr(s.ffn(s.n2(x))))
    def forward(s,U): return s.head(s.encode(U)[:,-1,:])
def Tt(a): return torch.tensor(np.asarray(a),dtype=torch.float32)
def mmse(p,t,m): return (((p-t)**2*m).sum(0)/m.sum(0).clamp(min=1.)).mean()
def stdz(tr):
    bm,bs=V.loc[tr,SB].to_numpy(float).mean(0),V.loc[tr,SB].to_numpy(float).std(0); bs[bs<1e-8]=1
    Bz=np.nan_to_num((V[SB].to_numpy(float)-bm)/bs)
    xm=np.array([np.nanmean(XL[tr,:,c]) for c in range(2)]); xs=np.array([np.nanstd(XL[tr,:,c]) for c in range(2)]); xs[xs<1e-8]=1
    return Bz,((XF-xm)/xs)*MK
def tok(i,Bz,Xz,j,q=False):
    if q: return np.concatenate([Bz[i],np.zeros(2),np.zeros(2),TE[j]])
    return np.concatenate([Bz[i],Xz[i,j]*MK[i,j],MK[i,j],TE[j]])
def pretrain(tr,Bz,Xz,seed):
    torch.manual_seed(seed); m=Scope(p=0.15)
    opt=optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-2)
    grp=[(Tt(np.stack([np.stack([tok(i,Bz,Xz,j) for j in range(h)]+[tok(i,Bz,Xz,h,True)]) for i in tr])),
          Tt(Xz[tr,h]),Tt(MK[tr,h])) for h in range(1,J60+1)]
    for ep in range(35):
        m.train(); opt.zero_grad()
        (sum(mmse(m(U),T_,M_) for U,T_,M_ in grp)/len(grp)).backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    return m
def emb(m,ix,Bz,Xz):
    m.eval(); U=Tt(np.stack([np.stack([tok(i,Bz,Xz,j) for j in range(J60+1)]) for i in ix]))
    with torch.no_grad(): return m.encode(U)[:,-1,:].numpy()
def lrfit(Ftr,ytr,Fte):
    sc=StandardScaler().fit(Ftr)
    mo=LogisticRegression(C=0.5,class_weight='balanced',solver='liblinear',max_iter=5000,random_state=SEED)
    mo.fit(sc.transform(Ftr),ytr); return mo.predict_proba(sc.transform(Fte))[:,1]

y=V['y_noncr90'].to_numpy().astype(int)
oof=np.full((N_REP,n),np.nan); t0=time.time()
for r in range(N_REP):
    for tri,tei in StratifiedKFold(N_OUT,shuffle=True,random_state=SEED+r).split(np.zeros(n),y):
        Bz,Xz=stdz(tri); m=pretrain(tri,Bz,Xz,SEED+100*r)
        oof[r,tei]=lrfit(np.hstack([emb(m,tri,Bz,Xz),Bz[tri]]),y[tri],
                         np.hstack([emb(m,tei,Bz,Xz),Bz[tei]]))
    print(f'  lan lap {r+1}/{N_REP} ({time.time()-t0:.0f}s)',flush=True)
P=oof.ravel(); Y=np.tile(y,N_REP); yp=(P>=.5).astype(int); cm=confusion_matrix(Y,yp,labels=[0,1])
row={'Mô hình':'SCOPE','Accuracy':round(accuracy_score(Y,yp),3),
     'Precision':round(precision_score(Y,yp,zero_division=0),3),
     'Recall':round(recall_score(Y,yp,zero_division=0),3),
     'Macro F1':round(f1_score(Y,yp,average='macro',zero_division=0),3),
     'F1 lớp 1':round(f1_score(Y,yp,zero_division=0),3),
     'ROC-AUC':round(roc_auc_score(Y,P),3),'TN':cm[0,0],'FP':cm[0,1],'FN':cm[1,0],'TP':cm[1,1]}
pd.DataFrame([row]).to_csv(R+'vinmec_nested_scope_resp.csv',index=False)
np.save(R+'vinmec_scope_resp_oof.npy',oof)
print('\n=== SCOPE | Vinmec bai 3 | nested CV 3x10 ===')
print(pd.DataFrame([row]).drop(columns=['TN','FP','FN','TP']).to_string(index=False))
print(f'thoi gian {time.time()-t0:.0f}s')
