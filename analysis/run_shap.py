# Out-of-fold SHAP for Random Forest across the nested CV, using the configs the inner loop actually chose.
import numpy as np, pickle, sys, ast, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.model_selection import StratifiedKFold
import shap

z = np.load(R+'ckpt_rerun_grid2.npz', allow_pickle=True)
RFI = MODELS.index('RandomForest')
store = {}
for k,t in TASKS.items():
    X, y, key = t['X'], t['y'], t['key']
    cfgs = [ast.literal_eval(s) for s in z['c'+key]]      # 50 entries, order r*5+f
    oof_saved = z['o'+key][RFI]
    n, nf = X.shape
    S = np.full((N_REP, n, nf), np.nan)                   # SHAP per repeat, out-of-fold
    V = np.full((N_REP, n, nf), np.nan)                   # the imputed values the model saw
    P = np.full((N_REP, n), np.nan)
    t0=time.time()
    for r in range(N_REP):
        for f,(tri,tei) in enumerate(StratifiedKFold(N_OUT,shuffle=True,random_state=SEED+r).split(X,y)):
            seed = SEED+100*r+f
            p = cfgs[r*N_OUT+f]
            m,A,B,prob = fit_model('RandomForest', p, X[tri], y[tri], X[tei], seed)
            P[r,tei] = prob
            ex = shap.TreeExplainer(m)
            sv = ex.shap_values(B, check_additivity=False)
            sv = np.asarray(sv)
            if sv.ndim==3:                                 # (n, features, classes)
                sv = sv[:,:,1] if sv.shape[-1]==2 else sv[...,0]
            S[r,tei,:] = sv
            V[r,tei,:] = B
    dev = np.abs(P-oof_saved).max()
    print(f"{key}: n={n} bien={nf} | lech lon nhat giua du doan RF chay lai va ban da luu = {dev:.2e} | {time.time()-t0:.0f}s")
    store[key] = dict(shap=S.mean(0), vals=V.mean(0), cols=t['cols'], y=y, title=t['title'], dev=float(dev))
pickle.dump(store, open(R+'shap_store.pkl','wb'))
print('da luu shap_store.pkl')
for k,v in store.items():
    order=np.argsort(-np.abs(v['shap']).mean(0))
    print('\n', k, '- xep hang theo |SHAP| trung binh:')
    for i in order:
        print(f"   {VN.get(v['cols'][i],v['cols'][i]):22s} {np.abs(v['shap'][:,i]).mean():.4f}")
