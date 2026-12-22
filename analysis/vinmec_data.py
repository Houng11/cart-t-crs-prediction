"""Rebuild the Vinmec CRS feature set from raw_data.xlsx (the cleaned workbook is not available here)."""
import pandas as pd, numpy as np, re
U='data/raw/raw_data.xlsx'

cl=pd.read_excel(U,'Clinical Raw data')
cl=cl[cl['Mã BN'].astype(str).str.match(r'^BN\d+$') & cl['Tuổi'].notna()].copy()
cl['pid']=cl['Mã BN'].astype(str).str.strip()

pi=pd.read_excel(U,'Patient info',header=None)
h=pi.iloc[3].tolist(); pi=pi.iloc[4:].copy(); pi.columns=[str(c) for c in h]
pi=pi[pi['Project ID'].astype(str).str.match(r'^BN\d+$')].copy()
pi['pid']=pi['Project ID'].astype(str).str.strip()
sex=pi.set_index('pid')['Giới tính'].astype(str).str.strip()

hq=pd.read_excel(U,'Hiệu quảSurvival',header=None)
hrow=next(r for r in range(len(hq)) if any('Liều truyền' in str(v) for v in hq.iloc[r]))
hdr=[str(v).strip() for v in hq.iloc[hrow]]
body=hq.iloc[hrow+1:].copy(); body.columns=hdr
idc=next(c for c in hdr if re.search(r'(?i)project|mã|code|ID', c) and body[c].astype(str).str.match(r'^BN\d+$').any())
dosec=next(c for c in hdr if 'Liều truyền' in c)
body=body[body[idc].astype(str).str.match(r'^BN\d+$')]
dose=body.set_index(body[idc].astype(str).str.strip())[dosec]
dose=pd.to_numeric(dose,errors='coerce')

fu=pd.read_excel(U,'CART and B cell follow up',header=None)
fh=[str(v).strip() for v in fu.iloc[4]]
fb=fu.iloc[5:].copy(); fb.columns=fh
fb=fb[fb['Project ID'].astype(str).str.match(r'^\d+$')]          # so thu tu, khong phai ma BN
fb['PID']=pd.to_numeric(fb['PID'],errors='coerce')
bcell_pre=pd.to_numeric(fb.iloc[:,5],errors='coerce')/1000.0    # cot 'Before CAR T inf' phan B cell
# Te bao B ghi theo cells/mL trong file goc; chia 1000 de ve cells/uL cho cung don vi voi CAR-T
bmap=dict(zip(fb['PID'],bcell_pre))

def il6(v):
    s=str(v).strip()
    if s.startswith('<'):
        return float(re.findall(r'[\d.]+',s)[0]), 1
    try: return float(s), 0
    except: return np.nan, 0

rows=[]
for _,r in cl.iterrows():
    v,lod=il6(r['IL6 trước truyền CAR-T'])
    rows.append(dict(pid=r['pid'], PID=r['PID'],
        age=float(r['Tuổi']),
        sex_male=1.0 if str(sex.get(r['pid'],'')).lower().startswith('m') else 0.0,
        diagnosis_ALL=1.0 if str(r['Chẩn đoán']).strip().upper()=='ALL' else 0.0,
        il6_log1p=np.log1p(v) if v==v else np.nan, il6_below_lod=float(lod),
        car_t_dose=float(dose.get(r['pid'],np.nan)),
        B_cell_preinfusion_log1p=np.log1p(bmap.get(r['PID'],np.nan)),
        crs_grade=pd.to_numeric(r['CRS grade'],errors='coerce')))
V=pd.DataFrame(rows)
V['y_crs']=(V['crs_grade']>=1).astype(int)
FEATS=['age','sex_male','diagnosis_ALL','il6_log1p','il6_below_lod','car_t_dose','B_cell_preinfusion_log1p']
VN_V={'age':'Tuổi','sex_male':'Giới (nam)','diagnosis_ALL':'Chẩn đoán ALL','il6_log1p':'IL-6 trước truyền (log)',
      'il6_below_lod':'IL-6 dưới ngưỡng đo','car_t_dose':'Liều CAR-T','B_cell_preinfusion_log1p':'B-cell trước truyền (log)'}

if __name__=='__main__':
    print(V[['pid','age','sex_male','diagnosis_ALL','il6_log1p','il6_below_lod','car_t_dose','B_cell_preinfusion_log1p','crs_grade','y_crs']].to_string(index=False))
    print('\nso benh nhan:',len(V),'| CRS>=1:',int(V.y_crs.sum()),'| CRS=0:',int((V.y_crs==0).sum()))
    print('thieu theo bien:',V[FEATS].isna().sum().to_dict())

# ---------------- chuoi thoi gian B-cell va CAR-T trong mau ngoai vi ----------------
DAY_COLS = {3.5:0, 7:1, 10:2, 14:3, 21:4, 30:5, 60:6, 90:7}
VDAYS = [0, 3.5, 7, 10, 14, 21, 30, 60, 90]      # 0 = truoc truyen
_fu = pd.read_excel(U,'CART and B cell follow up',header=None)
_fh = [str(v).strip() for v in _fu.iloc[4]]
_fb = _fu.iloc[5:].copy(); _fb.columns = range(len(_fh))
_fb = _fb[pd.to_numeric(_fb[2],errors='coerce').notna()].copy()
_fb['PID'] = pd.to_numeric(_fb[2],errors='coerce')
# B cell PB tuyet doi: cot 5 (truoc truyen) .. 13 (D90);  CAR-T PB tuyet doi: cot 28 (D3/4) .. 35 (D90)
_B = {0:5, 3.5:6, 7:7, 10:8, 14:9, 21:10, 30:11, 60:12, 90:13}
_C = {3.5:28, 7:29, 10:30, 14:31, 21:32, 30:33, 60:34, 90:35}
def _series(pid, mapping):
    r = _fb[_fb['PID']==pid]
    if len(r)==0: return {d:np.nan for d in VDAYS}
    r = r.iloc[0]
    out={}
    for d in VDAYS:
        c = mapping.get(d)
        out[d] = pd.to_numeric(pd.Series([r[c]]),errors='coerce').iloc[0] if c is not None else np.nan
    return out
# Te bao B: chia 1000 de doi cells/mL -> cells/uL. CAR-T da san cells/uL.
SER_B = {row.pid: {d: (v/1000.0 if v==v else v) for d,v in _series(row.PID,_B).items()} for row in V.itertuples()}
SER_C = {row.pid: _series(row.PID,_C) for row in V.itertuples()}

# ---------------- nhan dap ung ----------------
_hq = pd.read_excel(U,'Hiệu quảSurvival',header=None)
_hr = next(r for r in range(len(_hq)) if any('Đáp ứng D90' in str(v) for v in _hq.iloc[r]))
_hh = [str(v).strip() for v in _hq.iloc[_hr]]
_hb = _hq.iloc[_hr+1:].copy(); _hb.columns = _hh
_hb = _hb[_hb['Mã BN'].astype(str).str.match(r'^BN\d+$')]
_resp = _hb.set_index(_hb['Mã BN'].astype(str).str.strip())
def _norm(v):
    s=str(v).strip().upper()
    if s.startswith('CR'): return 'CR'
    if s in ('NAN','','NONE'): return np.nan
    return 'non-CR'
V['resp_D30'] = V['pid'].map(lambda k: _norm(_resp['Đáp ứng D30'].get(k,np.nan)) if k in _resp.index else np.nan)
V['resp_D90'] = V['pid'].map(lambda k: _norm(_resp['Đáp ứng D90'].get(k,np.nan)) if k in _resp.index else np.nan)
V['y_noncr90'] = V['resp_D90'].map({'CR':0,'non-CR':1})
