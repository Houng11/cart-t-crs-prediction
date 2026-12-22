# SCOPE cross-cohort, 3-month outcome - same code as the recorded run, but keeping per-patient probabilities.
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim, time, warnings, pickle
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, brier_score_loss
warnings.filterwarnings('ignore'); torch.set_num_threads(2)
R='results/'
M=pd.read_pickle(R+'M.pkl'); F=pd.read_pickle(R+'F.pkl')
BASE=['age','sex_male','ecog','dx_DLBCL','dx_TFL','stage','ipi','lines_therapy','bulky','prior_sct']
DAYS=[0,7,14,21,28]; CH=['CD4','CD8']; TAU=8; TMAX=28.; SEED=42
N_REP=10; N_OUT=5; N_IN=3; MAX_EP=100; PATIENCE=15
n=len(M); X=np.full((n,5,2),np.nan)
for j,d in enumerate(DAYS):
    if d==0: continue
    for c,ch in enumerate(CH): X[:,j,c]=F[f'{ch}_D{d}_log1p'].to_numpy()
Mask=np.isfinite(X).astype(np.float32); Xf=np.nan_to_num(X); B_raw=F[BASE].to_numpy(float)
TE=np.stack([np.array([np.sin(d/(TMAX**(k/TAU))) if k%2==0 else np.cos(d/(TMAX**(k/TAU))) for k in range(TAU)]) for d in DAYS])
class Scope(nn.Module):
    def __init__(s,din=22,dm=8,nh=2,dff=16,p=0.15):
        super().__init__()
        s.proj=nn.Linear(din,dm); s.drop=nn.Dropout(p)
        s.n1=nn.LayerNorm(dm); s.att=nn.MultiheadAttention(dm,nh,dropout=p,batch_first=True)
        s.n2=nn.LayerNorm(dm); s.ffn=nn.Sequential(nn.Linear(dm,dff),nn.GELU(),nn.Dropout(p),nn.Linear(dff,dm))
        s.nf=nn.LayerNorm(dm); s.head=nn.Sequential(nn.Linear(dm,8),nn.GELU(),nn.Dropout(p),nn.Linear(8,2))
    def encode(s,U):
        L=U.shape[1]; cm=torch.triu(torch.ones(L,L,dtype=torch.bool),1)
        x=s.drop(s.proj(U)); q=s.n1(x)
        a,_=s.att(q,q,q,attn_mask=cm,need_weights=False); x=x+s.drop(a)
        x=x+s.drop(s.ffn(s.n2(x))); return s.nf(x)
    def forward(s,U): return s.head(s.encode(U)[:,-1,:])
def stdz(tr):
    bm,bs=B_raw[tr].mean(0),B_raw[tr].std(0); bs[bs<1e-8]=1.
    Bz=np.nan_to_num((B_raw-bm)/bs,nan=0.)
    xm=np.array([np.nanmean(X[tr,:,c]) for c in range(2)]); xs=np.array([np.nanstd(X[tr,:,c]) for c in range(2)]); xs[xs<1e-8]=1.
    return Bz,((Xf-xm)/xs)*Mask
def tok(i,Bz,Xz,j,q=False):
    if q: return np.concatenate([Bz[i],np.zeros(2),np.zeros(2),TE[j]])
    return np.concatenate([Bz[i],Xz[i,j]*Mask[i,j],Mask[i,j],TE[j]])
def Tt(a): return torch.tensor(a,dtype=torch.float32)
def mmse(p,t,m): return (((p-t)**2*m).sum(0)/m.sum(0).clamp(min=1.)).mean()
def split_val(tr,seed,frac=.2):
    rng=np.random.default_rng(seed); p=rng.permutation(len(tr)); k=max(4,int(round(frac*len(tr))))
    return tr[p[k:]],tr[p[:k]]
def pretrain(tr,Bz,Xz,seed,drop,wd):
    sub,val=split_val(tr,seed); torch.manual_seed(seed)
    mdl=Scope(p=drop); opt=optim.Adam(mdl.parameters(),lr=1e-2,weight_decay=wd)
    def grp(ix):
        return [(Tt(np.stack([np.stack([tok(i,Bz,Xz,j) for j in range(h)]+[tok(i,Bz,Xz,h,True)]) for i in ix])),
                 Tt(Xz[ix,h]),Tt(Mask[ix,h])) for h in (1,2,3,4)]
    gs,gv=grp(sub),grp(val); best,bst,bad=np.inf,None,0
    for ep in range(1,MAX_EP+1):
        mdl.train(); opt.zero_grad(); (sum(mmse(mdl(U),T_,M_) for U,T_,M_ in gs)/4).backward(); opt.step()
        mdl.eval()
        with torch.no_grad(): v=float(sum(mmse(mdl(U),T_,M_) for U,T_,M_ in gv)/4)
        if v<best-1e-6: best,bst,bad=v,{k:t.clone() for k,t in mdl.state_dict().items()},0
        else:
            bad+=1
            if bad>=PATIENCE: break
    if bst: mdl.load_state_dict(bst)
    return mdl
def emb(mdl,ix,Bz,Xz):
    mdl.eval(); U=Tt(np.stack([np.stack([tok(i,Bz,Xz,j) for j in range(5)]) for i in ix]))
    with torch.no_grad(): return mdl.encode(U)[:,-1,:].numpy()
def lrfit(Ftr,ytr,Fte):
    sc=StandardScaler().fit(Ftr)
    m=LogisticRegression(C=0.5,class_weight='balanced',solver='liblinear',max_iter=5000,random_state=SEED).fit(sc.transform(Ftr),ytr)
    return m.predict_proba(sc.transform(Fte))[:,1]
def wbrier(y,p): return brier_score_loss(y,p,sample_weight=compute_sample_weight('balanced',y))
SGRID=[{'drop':d,'wd':w} for d in (0.15,0.30) for w in (1e-4,1e-2)]
def scope_predict(tr,te,y_tr,seed):
    Bz,Xz=stdz(tr); best,bp=None,np.inf
    for p in SGRID:
        ip=np.full(len(tr),np.nan)
        for itr,ite in StratifiedKFold(N_IN,shuffle=True,random_state=seed).split(np.zeros(len(tr)),y_tr):
            m=pretrain(tr[itr],Bz,Xz,seed,p['drop'],p['wd'])
            ip[ite]=lrfit(np.hstack([emb(m,tr[itr],Bz,Xz),Bz[tr[itr]]]),y_tr[itr],
                          np.hstack([emb(m,tr[ite],Bz,Xz),Bz[tr[ite]]]))
        s=wbrier(y_tr,ip)
        if s<bp: bp,best=s,p
    m=pretrain(tr,Bz,Xz,seed,best['drop'],best['wd'])
    return lrfit(np.hstack([emb(m,tr,Bz,Xz),Bz[tr]]),y_tr,np.hstack([emb(m,te,Bz,Xz),Bz[te]])), best
r3=M['Response (3 months)'].astype(str).str.strip()
y3=np.where(r3=='CR',0.,np.where(r3.isin(['PD','PR','SD']),1.,np.nan))
msk=np.isfinite(y3)&(Mask[:,1,0]==1); idx=np.flatnonzero(msk); y=y3[msk].astype(int); coh=M['cohort'].to_numpy()[msk]
out={}
t0=time.time()
for a,b in [('discovery','validation'),('validation','discovery')]:
    tr=idx[coh==a]; te=idx[coh==b]; ytr=y[coh==a]; yte=y[coh==b]
    p,best=scope_predict(tr,te,ytr,SEED)
    out[a]=(yte.copy(),p.copy())
    print(f'{a} -> {b}: n={len(yte)} lop1={int(yte.sum())} Acc={accuracy_score(yte,(p>=.5).astype(int)):.3f} '
          f'MacroF1={f1_score(yte,(p>=.5).astype(int),average="macro"):.3f} AUC={roc_auc_score(yte,p):.3f} '
          f'cfg={best} ({time.time()-t0:.0f}s)',flush=True)
pickle.dump(out,open(R+'scope_cross_preds.pkl','wb'))
print('da luu scope_cross_preds.pkl')
