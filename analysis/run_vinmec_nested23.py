"""Vinmec bai 2 va bai 3 bang nested CV: 3 fold ngoai x 10 lan lap, 2 fold trong.
Cung thiet ke da dung cho bai 1, de ca ba muc trong phan Vinmec nhat quan."""
import numpy as np, pandas as pd, pickle, sys, warnings, torch, torch.nn as nn, torch.optim as optim, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings('ignore')
torch.set_num_threads(2)
from vinmec_data import V, FEATS, SER_B, SER_C, VDAYS
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score, precision_score,
                             recall_score, brier_score_loss, confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight
from common import GRID, MODELS, fit_model
R='results/'; SEED, N_REP, N_OUT, N_IN = 42, 10, 3, 2

n=len(V); pid=V['pid'].tolist()
Xr=np.full((n,len(VDAYS),2),np.nan)
for i,k in enumerate(pid):
    for j,d in enumerate(VDAYS):
        Xr[i,j,0]=SER_C[k][d]; Xr[i,j,1]=SER_B[k][d]
XL=np.log1p(np.clip(Xr,0,None)); MK=np.isfinite(XL).astype(np.float32); XF=np.nan_to_num(XL)
J30,J60,J90=VDAYS.index(30),VDAYS.index(60),VDAYS.index(90); CHN=['CAR-T','B-cell']
def wbrier(a,p): return brier_score_loss(a,p,sample_weight=compute_sample_weight('balanced',a))

# ---------------- SCOPE ----------------
SB=[f for f in FEATS if f!='il6_below_lod']
TAU=8; TMAX=90.
TE=np.stack([[np.sin(d/(TMAX**(k/TAU))) if k%2==0 else np.cos(d/(TMAX**(k/TAU))) for k in range(TAU)] for d in VDAYS])
class Blk(nn.Module):
    def __init__(s,dm=8,nh=2,dff=16,p=0.15):
        super().__init__(); s.n1=nn.LayerNorm(dm)
        s.att=nn.MultiheadAttention(dm,nh,dropout=p,batch_first=True); s.n2=nn.LayerNorm(dm)
        s.ffn=nn.Sequential(nn.Linear(dm,dff),nn.GELU(),nn.Dropout(p),nn.Linear(dff,dm)); s.dr=nn.Dropout(p)
    def forward(s,x,cm):
        q=s.n1(x); a,_=s.att(q,q,q,attn_mask=cm,need_weights=False)
        x=x+s.dr(a); return x+s.dr(s.ffn(s.n2(x)))
class Scope(nn.Module):
    def __init__(s,din=18,dm=8,p=0.15):
        super().__init__(); s.proj=nn.Linear(din,dm); s.dr=nn.Dropout(p)
        s.enc=Blk(dm,p=p); s.nf=nn.LayerNorm(dm)
        s.head=nn.Sequential(nn.Linear(dm,8),nn.GELU(),nn.Dropout(p),nn.Linear(8,2))
    def forward(s,U):
        L=U.shape[1]; cm=torch.triu(torch.ones(L,L,dtype=torch.bool),1)
        h=s.enc(s.dr(s.proj(U)),cm); return s.head(s.nf(h)[:,-1,:])
def Tt(a): return torch.tensor(np.asarray(a),dtype=torch.float32)
def mmse(p,t,m): return (((p-t)**2*m).sum(0)/m.sum(0).clamp(min=1.)).mean()
def tokens(ix,Bz,Xz,upto,tgt):
    out=[]
    for i in ix:
        seq=[np.concatenate([Bz[i],Xz[i,j]*MK[i,j],MK[i,j],TE[j]]) for j in range(upto+1)]
        seq.append(np.concatenate([Bz[i],np.zeros(2),np.zeros(2),TE[tgt]]))
        out.append(np.stack(seq))
    return Tt(np.stack(out))
def scope_forecast(tr,te,seed=SEED):
    bm,bs=V.loc[tr,SB].to_numpy(float).mean(0),V.loc[tr,SB].to_numpy(float).std(0); bs[bs<1e-8]=1
    Bz=np.nan_to_num((V[SB].to_numpy(float)-bm)/bs)
    xm=np.array([np.nanmean(XL[tr,:,c]) for c in range(2)]); xs=np.array([np.nanstd(XL[tr,:,c]) for c in range(2)]); xs[xs<1e-8]=1
    Xz=((XF-xm)/xs)*MK
    torch.manual_seed(seed); m=Scope(); opt=optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-2)
    for ep in range(35):
        m.train(); opt.zero_grad(); loss=0
        for h in range(1,J30+1):
            loss=loss+mmse(m(tokens(tr,Bz,Xz,h-1,h)),Tt(Xz[tr,h]),Tt(MK[tr,h]))
        (loss/J30).backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    opt=optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-2)
    for ep in range(65):
        m.train(); opt.zero_grad()
        l=.5*(mmse(m(tokens(tr,Bz,Xz,J30,J60)),Tt(Xz[tr,J60]),Tt(MK[tr,J60]))
             +mmse(m(tokens(tr,Bz,Xz,J30,J90)),Tt(Xz[tr,J90]),Tt(MK[tr,J90])))
        l=l+.25*mmse(m(tokens(tr,Bz,Xz,J30-1,J30)),Tt(Xz[tr,J30]),Tt(MK[tr,J30]))
        l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    m.eval()
    with torch.no_grad():
        return {lab:m(tokens(te,Bz,Xz,J30,jd)).numpy()*xs+xm for jd,lab in ((J60,60),(J90,90))}

# ======== BAI 2: nested CV ========
t0=time.time()
acc={}   # (pid,day,ch) -> list du bao qua cac lan lap
for r in range(N_REP):
    for tri,tei in KFold(N_OUT,shuffle=True,random_state=SEED+r).split(np.arange(n)):
        pr=scope_forecast(tri,tei,seed=SEED+100*r)
        for k,i in enumerate(tei):
            for lab,jd in ((60,J60),(90,J90)):
                for c in range(2):
                    dl=np.nanmedian(XL[tri,jd,c]-XL[tri,J30,c])
                    acc.setdefault((pid[i],lab,CHN[c]),[]).append(
                        dict(scope=float(pr[lab][k,c]),locf=float(XL[i,J30,c]),
                             trend=float(XL[i,J30,c]+dl),true=float(XL[i,jd,c]),d30=float(XL[i,J30,c])))
    print(f'  lan lap {r+1}/{N_REP}  ({time.time()-t0:.0f}s)',flush=True)
rows=[]
for (p_,lab,ch),lst in acc.items():
    rows.append(dict(pid=p_,day=lab,ch=ch,true=lst[0]['true'],d30=lst[0]['d30'],
                     scope=float(np.mean([x['scope'] for x in lst])),
                     locf=lst[0]['locf'],trend=float(np.mean([x['trend'] for x in lst]))))
P=pd.DataFrame(rows); P.to_csv(R+'vinmec_nested_forecast_perpatient.csv',index=False)
f2=[]
for lab in (60,90):
    for ch in CHN:
        s=P[(P.day==lab)&(P.ch==ch)]
        f2.append({'Mốc':f'D{lab}','Kênh':ch,'n':len(s),
                   'SCOPE':round(float((s.scope-s.true).abs().mean()),3),
                   'LOCF D30':round(float((s.locf-s.true).abs().mean()),3),
                   'Train Median Trend':round(float((s.trend-s.true).abs().mean()),3)})
t2=pd.DataFrame(f2); t2.to_csv(R+'vinmec_nested_forecast.csv',index=False)
print('=== BAI 2 | nested CV 3x10 | MAE thang log1p ==='); print(t2.to_string(index=False)); print()

# ======== BAI 3: nested CV ========
y3=V['y_noncr90'].to_numpy().astype(int)
hist=np.concatenate([XF[:,:J60+1,0],XF[:,:J60+1,1]],axis=1)
X3=np.hstack([V[FEATS].to_numpy(float),hist])
oof=np.full((len(MODELS),N_REP,n),np.nan)
for r in range(N_REP):
    for tri,tei in StratifiedKFold(N_OUT,shuffle=True,random_state=SEED+r).split(X3,y3):
        seed=SEED+100*r
        inner=list(StratifiedKFold(N_IN,shuffle=True,random_state=seed).split(X3[tri],y3[tri]))
        for mi,nm in enumerate(MODELS):
            if nm=='Prior': oof[mi,r,tei]=y3[tri].mean(); continue
            best,bp=None,np.inf
            for pc in GRID[nm]:
                ip=np.full(len(tri),np.nan)
                for itr,ite in inner:
                    ip[ite]=fit_model(nm,pc,X3[tri][itr],y3[tri][itr],X3[tri][ite],seed)[3]
                sc=wbrier(y3[tri],ip)
                if sc<bp: bp,best=sc,pc
            oof[mi,r,tei]=fit_model(nm,best,X3[tri],y3[tri],X3[tei],seed)[3]
rows=[]
for mi,nm in enumerate(MODELS):
    Pv=oof[mi].ravel(); Y=np.tile(y3,N_REP); yp=(Pv>=.5).astype(int)
    cm=confusion_matrix(Y,yp,labels=[0,1])
    rows.append({'Mô hình':nm,'Accuracy':round(accuracy_score(Y,yp),3),
        'Precision':round(precision_score(Y,yp,zero_division=0),3),
        'Recall':round(recall_score(Y,yp,zero_division=0),3),
        'Macro F1':round(f1_score(Y,yp,average='macro',zero_division=0),3),
        'F1 lớp 1':round(f1_score(Y,yp,zero_division=0),3),
        'ROC-AUC':round(roc_auc_score(Y,Pv),3),
        'TN':cm[0,0],'FP':cm[0,1],'FN':cm[1,0],'TP':cm[1,1]})
res=pd.DataFrame(rows)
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
    lo,hi=_ci_pool(y3,oof[mi]); cis.append(f'[{lo:.3f}–{hi:.3f}]')
res['AUC KTC95%']=cis
res.to_csv(R+'vinmec_nested_response.csv',index=False)
pickle.dump(dict(oof3=oof,y3=y3,pid=pid),open(R+'vinmec_nested_store.pkl','wb'))
print('=== BAI 3 | khong dat CR tai D90 | nested CV 3x10 | 3 duong / 13 am ===')
print(res.drop(columns=['TN','FP','FN','TP']).to_string(index=False))
print(f'\nTong thoi gian {time.time()-t0:.0f}s')
