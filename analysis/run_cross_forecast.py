import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim, time, warnings
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, brier_score_loss, confusion_matrix)
warnings.filterwarnings('ignore'); torch.set_num_threads(2)
M=pd.read_pickle('M.pkl'); F=pd.read_pickle('F.pkl')
BASE=['age','sex_male','ecog','dx_DLBCL','dx_TFL','stage','ipi','lines_therapy','bulky','prior_sct']
DAYS=[0,7,14,21,28]; CH=['CD4','CD8']; TAU=8; TMAX=28.; SEED=42; N_IN=3; MAX_EP=100; PATIENCE=15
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
    return Bz,((Xf-xm)/xs)*Mask,xm,xs
def tok(i,Bz,Xz,j,q=False):
    if q: return np.concatenate([Bz[i],np.zeros(2),np.zeros(2),TE[j]])
    return np.concatenate([Bz[i],Xz[i,j]*Mask[i,j],Mask[i,j],TE[j]])
def Tt(a): return torch.tensor(a,dtype=torch.float32)
def mmse(p,t,m): return (((p-t)**2*m).sum(0)/m.sum(0).clamp(min=1.)).mean()
def split_val(tr,seed,frac=.2):
    rng=np.random.default_rng(seed); p=rng.permutation(len(tr)); k=max(4,int(round(frac*len(tr))))
    return tr[p[k:]],tr[p[:k]]
def mk(idx,Bz,Xz,hist,q): return Tt(np.stack([np.stack([tok(i,Bz,Xz,j) for j in hist]+[tok(i,Bz,Xz,q,True)]) for i in idx]))
def pretrain_cls(tr,Bz,Xz,seed,drop,wd,HMAX):
    sub,val=split_val(tr,seed); torch.manual_seed(seed)
    mdl=Scope(p=drop); opt=optim.Adam(mdl.parameters(),lr=1e-2,weight_decay=wd)
    def grp(ix): return [(mk(ix,Bz,Xz,list(range(h)),h),Tt(Xz[ix,h]),Tt(Mask[ix,h])) for h in range(1,HMAX+1)]
    gs,gv=grp(sub),grp(val); best,bst,bad=np.inf,None,0
    for ep in range(MAX_EP):
        mdl.train(); opt.zero_grad(); (sum(mmse(mdl(U),T_,M_) for U,T_,M_ in gs)/len(gs)).backward(); opt.step()
        mdl.eval()
        with torch.no_grad(): v=float(sum(mmse(mdl(U),T_,M_) for U,T_,M_ in gv)/len(gv))
        if v<best-1e-6: best,bst,bad=v,{k:t.clone() for k,t in mdl.state_dict().items()},0
        else:
            bad+=1
            if bad>=PATIENCE: break
    if bst: mdl.load_state_dict(bst)
    return mdl
def emb(mdl,ix,Bz,Xz,L):
    mdl.eval(); U=Tt(np.stack([np.stack([tok(i,Bz,Xz,j) for j in range(L)]) for i in ix]))
    with torch.no_grad(): return mdl.encode(U)[:,-1,:].numpy()
def lrfit(Ftr,ytr,Fte):
    sc=StandardScaler().fit(Ftr)
    m=LogisticRegression(C=0.5,class_weight='balanced',solver='liblinear',max_iter=5000,random_state=SEED).fit(sc.transform(Ftr),ytr)
    return m.predict_proba(sc.transform(Fte))[:,1]
def wbrier(y,p): return brier_score_loss(y,p,sample_weight=compute_sample_weight('balanced',y))
def boot(y,p,B=2000,seed=7):
    rng=np.random.default_rng(seed); i0,i1=np.flatnonzero(y==0),np.flatnonzero(y==1); o=[]
    for _ in range(B):
        s=np.concatenate([rng.choice(i0,len(i0),True),rng.choice(i1,len(i1),True)]); o.append(roc_auc_score(y[s],p[s]))
    return np.percentile(o,[2.5,97.5])
SGRID=[{'drop':d,'wd':w} for d in (0.15,0.30) for w in (1e-4,1e-2)]
def scope_cls(tr,te,ytr,seed,HMAX,L):
    Bz,Xz,_,_=stdz(tr); best,bp=None,np.inf
    for p in SGRID:
        ip=np.full(len(tr),np.nan)
        for itr,ite in StratifiedKFold(N_IN,shuffle=True,random_state=seed).split(np.zeros(len(tr)),ytr):
            m=pretrain_cls(tr[itr],Bz,Xz,seed,p['drop'],p['wd'],HMAX)
            ip[ite]=lrfit(np.hstack([emb(m,tr[itr],Bz,Xz,L),Bz[tr[itr]]]),ytr[itr],
                          np.hstack([emb(m,tr[ite],Bz,Xz,L),Bz[tr[ite]]]))
        s=wbrier(ytr,ip)
        if s<bp: bp,best=s,p
    m=pretrain_cls(tr,Bz,Xz,seed,best['drop'],best['wd'],HMAX)
    return lrfit(np.hstack([emb(m,tr,Bz,Xz,L),Bz[tr]]),ytr,np.hstack([emb(m,te,Bz,Xz,L),Bz[te]])),best
# ---- 1. chéo nhóm cho bài 30 ngày (chuỗi D0–D14, HMAX=2, L=3)
r30=M['Response (30 days)'].astype(str).str.strip(); y30=(r30!='CR').astype(int).to_numpy()
coh=M['cohort'].to_numpy(); hD7=Mask[:,1,0]==1
rows=[]; PP=[]; t0=time.time()
for a,b in [('discovery','validation'),('validation','discovery')]:
    tr=np.flatnonzero(hD7&(coh==a)); te=np.flatnonzero(hD7&(coh==b))
    p,best=scope_cls(tr,te,y30[tr],SEED,2,3); yte=y30[te]; yp=(p>=.5).astype(int)
    cm=confusion_matrix(yte,yp,labels=[0,1]); lo,hi=boot(yte,p)
    rows.append({'Bài toán':'Không CR 30 ngày','Huấn luyện':a,'Kiểm tra':b,'n test':len(yte),'lớp 1':int(yte.sum()),
                 'Accuracy':round(accuracy_score(yte,yp),3),'Macro F1':round(f1_score(yte,yp,average='macro',zero_division=0),3),
                 'ROC-AUC':round(roc_auc_score(yte,p),3),'AUC KTC95%':f'[{lo:.3f}–{hi:.3f}]','Cấu hình':str(best),
                 'TN':cm[0,0],'FP':cm[0,1],'FN':cm[1,0],'TP':cm[1,1]})
    print(f'  30 ngày {a}->{b} xong {time.time()-t0:.0f}s',flush=True)
sc30=pd.DataFrame(rows); sc30.to_csv('scope_cheo_nhom_30ngay.csv',index=False)
print(sc30.drop(columns=['TN','FP','FN','TP']).to_string(index=False))

def train_fc(tr,Bz,Xz,seed,drop,wd):
    sub,val=split_val(tr,seed); torch.manual_seed(seed)
    mdl=Scope(p=drop); opt=optim.Adam(mdl.parameters(),lr=1e-2,weight_decay=wd)
    U1s,U1v=mk(sub,Bz,Xz,[0],1),mk(val,Bz,Xz,[0],1)
    T1s,M1s,T1v,M1v=Tt(Xz[sub,1]),Tt(Mask[sub,1]),Tt(Xz[val,1]),Tt(Mask[val,1])
    best,bst,bad=np.inf,None,0
    for ep in range(MAX_EP):
        mdl.train(); opt.zero_grad(); mmse(mdl(U1s),T1s,M1s).backward(); opt.step()
        mdl.eval()
        with torch.no_grad(): v=float(mmse(mdl(U1v),T1v,M1v))
        if v<best-1e-6: best,bst,bad=v,{k:t.clone() for k,t in mdl.state_dict().items()},0
        else:
            bad+=1
            if bad>=PATIENCE: break
    if bst: mdl.load_state_dict(bst)
    U14s,U14v=mk(sub,Bz,Xz,[0,1],2),mk(val,Bz,Xz,[0,1],2); U28s,U28v=mk(sub,Bz,Xz,[0,1],4),mk(val,Bz,Xz,[0,1],4)
    A=[Tt(Xz[sub,2]),Tt(Mask[sub,2]),Tt(Xz[sub,4]),Tt(Mask[sub,4])]
    Bv=[Tt(Xz[val,2]),Tt(Mask[val,2]),Tt(Xz[val,4]),Tt(Mask[val,4])]
    opt=optim.Adam(mdl.parameters(),lr=5e-3,weight_decay=wd); best,bst,bad=np.inf,None,0
    for ep in range(MAX_EP):
        mdl.train(); opt.zero_grad()
        (.5*(mmse(mdl(U14s),A[0],A[1])+mmse(mdl(U28s),A[2],A[3]))+.25*mmse(mdl(U1s),T1s,M1s)).backward(); opt.step()
        mdl.eval()
        with torch.no_grad(): v=float(.5*(mmse(mdl(U14v),Bv[0],Bv[1])+mmse(mdl(U28v),Bv[2],Bv[3])))
        if v<best-1e-6: best,bst,bad=v,{k:t.clone() for k,t in mdl.state_dict().items()},0
        else:
            bad+=1
            if bad>=PATIENCE: break
    if bst: mdl.load_state_dict(bst)
    return mdl
def pred_fc(mdl,ix,Bz,Xz,jd):
    mdl.eval()
    with torch.no_grad(): return mdl(mk(ix,Bz,Xz,[0,1],jd)).numpy()
def val_err(mdl,ix,Bz,Xz):
    e=[]
    for jd in (2,4):
        p=pred_fc(mdl,ix,Bz,Xz,jd); m=Mask[ix,jd]
        if m.sum()>0: e.append(float((((p-Xz[ix,jd])**2*m).sum()/m.sum())))
    return float(np.mean(e)) if e else np.inf
j7,j14,j28=1,2,4
fc_idx=np.flatnonzero((Mask[:,j7,0]==1)&((Mask[:,j14,0]==1)|(Mask[:,j28,0]==1)))
print('Forecast: discovery',int((coh[fc_idx]=='discovery').sum()),'| validation',int((coh[fc_idx]=='validation').sum()))
rows=[]; PP=[]; t0=time.time()
for a,b in [('discovery','validation'),('validation','discovery')]:
    tr=fc_idx[coh[fc_idx]==a]; te=fc_idx[coh[fc_idx]==b]
    Bz,Xz,xm,xs=stdz(tr); best,bp=None,np.inf
    for p in SGRID:
        errs=[]
        for itr,ite in KFold(N_IN,shuffle=True,random_state=SEED).split(tr):
            m=train_fc(tr[itr],Bz,Xz,SEED,p['drop'],p['wd']); errs.append(val_err(m,tr[ite],Bz,Xz))
        s=float(np.mean(errs))
        if s<bp: bp,best=s,p
    mdl=train_fc(tr,Bz,Xz,SEED,best['drop'],best['wd'])
    Ftr=np.hstack([Bz[tr],Xz[tr,j7]]); Fte=np.hstack([Bz[te],Xz[te,j7]])
    for day,jd in [(14,2),(28,4)]:
        obs=Mask[te,jd,0]==1
        if obs.sum()==0: continue
        Ps=pred_fc(mdl,te,Bz,Xz,jd); trm=Mask[tr,jd,0]==1
        Pr=Ridge(alpha=1.0).fit(Ftr[trm],Xz[tr][trm,jd]).predict(Fte)
        Pl=Xz[te,j7].copy()
        dl=np.array([np.median((X[tr,jd,c]-X[tr,j7,c])[np.isfinite(X[tr,jd,c]-X[tr,j7,c])]) for c in range(2)])
        Pm=Xz[te,j7]+dl/xs
        for nm,Pz in [('SCOPE',Ps),('Ridge',Pr),('LOCF D7',Pl),('Train Median Trend',Pm)]:
            pl=np.clip(Pz*xs+xm,0,20)
            if nm=='SCOPE':
                for _k,_i in enumerate(te):
                    if obs[_k]:
                        PP.append({'tr':a,'te':b,'pid':int(_i),'day':int(day),
                                   'CD4_pred':float(pl[_k,0]),'CD8_pred':float(pl[_k,1]),
                                   'CD4_true':float(X[_i,jd,0]),'CD8_true':float(X[_i,jd,1]),
                                   'CD4_D7':float(X[_i,j7,0]),'CD8_D7':float(X[_i,j7,1])})
            for c,ch in enumerate(CH):
                err=np.abs(pl[obs][:,c]-X[te,jd,c][obs])
                rows.append({'Huấn luyện':a,'Kiểm tra':b,'Mốc':f'D{day}','Kênh':ch,'Mô hình':nm,
                             'n':int(obs.sum()),'MAE log1p':round(float(err.mean()),3),
                             'MAE cells/µL':round(float(np.abs(np.expm1(pl[obs][:,c])-np.expm1(X[te,jd,c][obs])).mean()),1),
                             'Cấu hình SCOPE':str(best)})
    print(f'  {a}->{b} xong {time.time()-t0:.0f}s',flush=True)
fcx=pd.DataFrame(rows); fcx.to_csv('scope_cheo_nhom_forecast.csv',index=False)
print('\n=== SCOPE-FORECAST, chéo nhóm (MAE log1p) ===')
print(fcx.pivot_table(index=['Huấn luyện','Kiểm tra','Mốc','Kênh'],columns='Mô hình',values='MAE log1p').round(3).to_string())
print('\nn mỗi ô:'); print(fcx.groupby(['Huấn luyện','Mốc'])['n'].first().to_string())

pd.DataFrame(PP).to_csv('cross_forecast_perpatient.csv',index=False)
print('da luu cross_forecast_perpatient.csv', len(PP),'dong')
