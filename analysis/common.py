"""Stanford locked designs: labels, masks, model builders — copied from the recorded pipeline."""
import numpy as np, pandas as pd, warnings, os
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
warnings.filterwarnings('ignore')

R = 'results/'
M = pd.read_pickle(R+'M.pkl'); F = pd.read_pickle(R+'F.pkl')
BASE = ['age','sex_male','ecog','dx_DLBCL','dx_TFL','stage','ipi','lines_therapy','bulky','prior_sct']
SEED, N_REP, N_OUT, N_IN = 42, 10, 5, 3

GRID = {'LogisticRegression':[{'C':c} for c in (0.03,0.1,0.5,2.0)],
        'DecisionTree':[{'max_depth':d,'min_samples_leaf':l} for d in (1,2,3) for l in (2,4)],
        'RandomForest':[{'max_depth':d,'min_samples_leaf':l} for d in (2,3,None) for l in (2,4)],
        'XGBoost':[{'max_depth':d,'n_estimators':ne,'reg_lambda':rl} for d in (1,2) for ne in (60,150) for rl in (5.,20.)]}
MODELS = list(GRID)+['Prior']

def build(nm,p,seed):
    if nm=='LogisticRegression':
        return LogisticRegression(penalty='l2',C=p['C'],class_weight='balanced',solver='liblinear',max_iter=5000,random_state=seed)
    if nm=='DecisionTree':
        return DecisionTreeClassifier(max_depth=p['max_depth'],min_samples_leaf=p['min_samples_leaf'],class_weight='balanced',random_state=seed)
    if nm=='RandomForest':
        return RandomForestClassifier(n_estimators=300,max_depth=p['max_depth'],min_samples_leaf=p['min_samples_leaf'],
                                      max_features='sqrt',class_weight='balanced_subsample',random_state=seed,n_jobs=1)
    return XGBClassifier(n_estimators=p['n_estimators'],max_depth=p['max_depth'],learning_rate=0.05,min_child_weight=0.1,
                         reg_lambda=p['reg_lambda'],reg_alpha=0.5,objective='binary:logistic',eval_metric='logloss',
                         random_state=seed,n_jobs=1)

def prep(Xtr,Xte,scale):
    im=SimpleImputer(strategy='median'); A=im.fit_transform(Xtr); B=im.transform(Xte)
    if scale:
        sc=StandardScaler(); A=sc.fit_transform(A); B=sc.transform(B)
    return A,B

def fit_model(nm,p,Xtr,ytr,Xte,seed):
    """Returns (fitted model, imputed/scaled train, imputed/scaled test, prob on test)."""
    A,B=prep(Xtr,Xte,nm=='LogisticRegression'); m=build(nm,p,seed)
    if nm=='XGBoost': m.fit(A,ytr,sample_weight=compute_sample_weight('balanced',ytr),verbose=False)
    else: m.fit(A,ytr)
    return m,A,B,m.predict_proba(B)[:,1]

def fitpred(nm,p,Xtr,ytr,Xte,seed):
    return fit_model(nm,p,Xtr,ytr,Xte,seed)[3]

# ---- labels and designs, exactly as in the recorded run ----
y_crs = (pd.to_numeric(M['Max CRS'],errors='coerce')>=2).astype(int).to_numpy()
_r3 = M['Response (3 months)'].astype(str).str.strip()
y3 = np.where(_r3=='CR',0,np.where(_r3.isin(['PD','PR','SD']),1,np.nan))
ok3 = np.isfinite(y3)
hD7 = F['CD4_D7_log1p'].notna().to_numpy()
COH = M['cohort'].to_numpy()

TASKS = {
 'crs': dict(title='CRS \u2265 2', mask=np.ones(len(M),bool), cols=BASE,                              yall=y_crs, key='crs'),
 'r3a': dict(title='Kh\u00f4ng CR t\u1ea1i 3 th\u00e1ng \u00b7 bi\u1ebfn n\u1ec1n', mask=ok3, cols=BASE, yall=y3, key='r3a'),
 'r3b': dict(title='Kh\u00f4ng CR t\u1ea1i 3 th\u00e1ng \u00b7 n\u1ec1n + CAR-T D7', mask=ok3&hD7,
             cols=BASE+['CD4_D7_log1p','CD8_D7_log1p'], yall=y3, key='r3b'),
}
for t in TASKS.values():
    m=t['mask']; t['y']=t['yall'][m].astype(int); t['X']=F.loc[m,t['cols']].to_numpy(float); t['coh']=COH[m]

VN = {'age':'Tu\u1ed5i','sex_male':'Gi\u1edbi (nam)','ecog':'ECOG','dx_DLBCL':'DLBCL','dx_TFL':'TFL',
      'stage':'Giai \u0111o\u1ea1n','ipi':'IPI','lines_therapy':'S\u1ed1 d\u00f2ng \u0111i\u1ec1u tr\u1ecb',
      'bulky':'Bulky','prior_sct':'Gh\u00e9p TB g\u1ed1c','CD4_D7_log1p':'CD4+ D7 (log)','CD8_D7_log1p':'CD8+ D7 (log)'}
