"""Ve lai toan bo hinh chuong 6 tu ket qua nested CV hien tai, giu dung kieu hinh cu."""
import numpy as np, pandas as pd, pickle, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogFormatter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vinmec_data import V, SER_B, SER_C, VDAYS
from sklearn.metrics import roc_curve

R = 'results/'; OUT = 'figures/'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Latin Modern Roman'],
                     'mathtext.fontset': 'cm', 'axes.unicode_minus': False,
                     'figure.dpi': 200, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
BLUE, ORANGE, GREY, GREEN = '#1F77B4', '#E8703A', '#9A9A9A', '#2E8B57'
def vn(x, nd=3): return f'{x:.{nd}f}'.replace('.', ',')
NAMES = {'LogisticRegression': 'Logistic Regression', 'DecisionTree': 'Decision Tree',
         'RandomForest': 'Random Forest', 'XGBoost': 'XGBoost', 'Prior': 'Prior',
         'SCOPE': 'SCOPE', 'SCOPE-CRS': 'SCOPE-CRS'}

pid = V['pid'].tolist()
y_crs = V['y_crs'].to_numpy().astype(int)
y3 = V['y_noncr90'].to_numpy().astype(int)

# ---------------------------------------------------------------- ma tran nham lan
def confusion_panels(rows, fname, labels, ncol=3, figw=None, title_pos=1.02):
    k = len(rows); nrow = int(np.ceil(k/ncol))
    figw = figw or (3.05*ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(figw, 2.75*nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[k:]: ax.axis('off')
    for a, (nm, cm) in zip(axes, rows):
        M = cm/cm.sum(1, keepdims=True)
        a.imshow(M, cmap='Blues', vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                a.text(j, i, vn(M[i, j], 2), ha='center', va='center', fontsize=15,
                       color='white' if M[i, j] > .55 else 'black')
        a.set_xticks([0, 1]); a.set_yticks([0, 1])
        a.set_xticklabels([f'Không\n{labels[0]}', f'Có\n{labels[0]}'], fontsize=10)
        a.set_yticklabels([f'Không {labels[0]}', f'Có {labels[0]}'], fontsize=10)
        a.set_title(NAMES.get(nm, nm), fontsize=13, pad=8)
        a.set_xlabel('Dự đoán', fontsize=11); a.set_ylabel('Thực tế', fontsize=11)
        for s in a.spines.values(): s.set_visible(False)
        a.tick_params(length=0)
    fig.tight_layout(); fig.savefig(OUT+fname); plt.close(fig)
    print('  ', fname)

crs = pd.read_csv(R+'vinmec_nested_crs.csv')
rows = [(nm, np.array([[a, b], [c, d]], float)) for nm, a, b, c, d
        in zip(crs['Mô hình'], crs.TN, crs.FP, crs.FN, crs.TP)]
confusion_panels(rows, 'M2_confusion_pooled.png', ['CRS'])

sc = pd.read_csv(R+'vinmec_nested_scope_crs.csv').iloc[0]
confusion_panels([('SCOPE-CRS', np.array([[sc.TN, sc.FP], [sc.FN, sc.TP]], float))],
                 'T1_confusion_pooled.png', ['CRS'], ncol=1, figw=3.3)

b3 = pd.read_csv(R+'vinmec_bai3_final.csv')
rows3 = [(nm, np.array([[a, b], [c, d]], float)) for nm, a, b, c, d
         in zip(b3['Mô hình'], b3.TN, b3.FP, b3.FN, b3.TP)]
confusion_panels(rows3, 'R2_confusion_pooled.png', ['CR'], ncol=3)

# ---------------------------------------------------------------- duong ROC
def roc_fig(oof, yv, names, fname, title_models):
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    for mi, nm in enumerate(names):
        if nm == 'Prior': continue
        P = oof[mi].ravel(); Y = np.tile(yv, oof.shape[1])
        fpr, tpr, _ = roc_curve(Y, P)
        ax.plot(fpr, tpr, lw=1.8, label=NAMES.get(nm, nm))
    ax.plot([0, 1], [0, 1], ls='--', color='black', lw=1.1, label='Mức ngẫu nhiên')
    ax.set_xlabel('Tỷ lệ báo nhầm', fontsize=12)
    ax.set_ylabel('Tỷ lệ phát hiện', fontsize=12)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: vn(v, 1)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: vn(v, 1)))
    ax.grid(alpha=.25, lw=.6); ax.legend(fontsize=10, frameon=False, loc='lower right')
    ax.set_title(title_models, fontsize=12)
    fig.tight_layout(); fig.savefig(OUT+fname); plt.close(fig)
    print('  ', fname)

st = pickle.load(open(R+'vinmec_store.pkl', 'rb'))
MODELS = ['LogisticRegression', 'DecisionTree', 'RandomForest', 'XGBoost', 'Prior']
roc_fig(st['oof'], y_crs, MODELS, 'M3_roc_pooled.png', 'Dự đoán CRS, gộp 10 lần lặp')

# ---------------------------------------------------------------- thanh F1
def f1_bars(df, fname, f1name):
    d = df.copy()
    lab = [NAMES.get(m, m) for m in d['Mô hình']]
    yy = np.arange(len(d))[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 0.72*len(d)+1.5))
    h = 0.34
    ax.barh(yy+h/2, d['Macro F1'], height=h, color=BLUE, label='Macro F1')
    ax.barh(yy-h/2, d[f1name], height=h, color=ORANGE, label=f1name)
    for v, p in zip(d['Macro F1'], yy+h/2):
        ax.text(v+.012, p, vn(v), va='center', fontsize=11)
    for v, p in zip(d[f1name], yy-h/2):
        ax.text(v+.012, p, vn(v), va='center', fontsize=11)
    ax.set_yticks(yy); ax.set_yticklabels(lab, fontsize=12)
    ax.set_xlim(0, 1.0); ax.set_xlabel('Giá trị chỉ số', fontsize=12)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: vn(v, 1)))
    if 'Prior' in list(d['Mô hình']):
        ax.axhline(yy[list(d['Mô hình']).index('Prior')]+0.5+h/2, color='black', lw=.8)
    ax.legend(fontsize=12, frameon=False, ncol=2, loc='lower center',
              bbox_to_anchor=(0.5, 1.01))
    ax.grid(axis='x', alpha=.25, lw=.6)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT+fname); plt.close(fig)
    print('  ', fname)

tn1 = pd.concat([crs[crs['Mô hình'] != 'Prior'],
                 pd.read_csv(R+'vinmec_nested_scope_crs.csv'),
                 crs[crs['Mô hình'] == 'Prior']], ignore_index=True)
tn1.to_csv(R+'vinmec_bai1_scope.csv', index=False)
f1_bars(tn1, 'T1_f1_bars.png', 'F1 CRS')
f1_bars(b3, 'R2_f1_bars.png', 'F1 lớp 1')

# ---------------------------------------------------------------- SHAP thac nuoc
sh = pickle.load(open(R+'vinmec_shapley_rep1.pkl', 'rb'))
GN = sh['groups']
PICK = ['BN09', 'BN10', 'BN14', 'BN05']
def waterfall(key, fname):
    d = sh[key]; phi, phi0, fx = d['phi'], d['phi0'], d['fx']
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.4))
    for a, k in zip(axes.ravel(), PICK):
        i = pid.index(k)
        order = np.argsort(-np.abs(phi[i]))
        labs = ['Điểm nền $\\varphi_0$']+[GN[j] for j in order]+['Dự đoán f(x)']
        yy = np.arange(len(labs))[::-1]
        a.barh(yy[0], phi0[i], color=GREY, height=.62)
        a.text(phi0[i]+.012, yy[0], vn(phi0[i], 2), va='center', fontsize=10)
        cur = phi0[i]
        for t, j in enumerate(order):
            v = phi[i, j]; lo = min(cur, cur+v)
            a.barh(yy[t+1], abs(v), left=lo, height=.62,
                   color=ORANGE if v > 0 else BLUE)
            a.plot([cur+v, cur+v], [yy[t+1]-.5, yy[t+1]+.31], color='#555555', lw=.7)
            lab = '0,000' if abs(v) < 5e-4 else ('+' if v > 0 else '−')+vn(abs(v))
            a.text(max(cur, cur+v)+.012, yy[t+1], lab, va='center', fontsize=10)
            cur += v
        a.plot([cur], [yy[-1]], 'o', color='black', ms=7)
        a.text(cur+.018, yy[-1], vn(cur, 2), va='center', fontsize=11, fontweight='bold')
        a.axvline(.5, ls='--', color='#555555', lw=1.1)
        a.set_yticks(yy); a.set_yticklabels(labs, fontsize=10.5)
        a.set_xlim(0, 1.12); a.set_xlabel('Xác suất có CRS', fontsize=11)
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, p: vn(v, 1)))
        th = 'không CRS' if y_crs[i] == 0 else 'có CRS'
        dung = (fx[i] >= .5) == (y_crs[i] == 1)
        a.set_title(f'{k}: thực tế {th} · dự đoán {"đúng" if dung else "sai"}',
                    fontsize=12, fontweight='bold')
        a.grid(axis='x', alpha=.22, lw=.6)
        for s in ['top', 'right']: a.spines[s].set_visible(False)
    hs = [plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
          plt.Rectangle((0, 0), 1, 1, color=BLUE),
          plt.Line2D([], [], ls='--', color='#555555'), plt.Line2D([], [], marker='o', ls='', color='black')]
    fig.legend(hs, ['Điểm nền $\\varphi_0$', 'Đẩy về phía có CRS ($\\varphi_j>0$)',
                    'Kéo về phía không CRS ($\\varphi_j<0$)', 'Ngưỡng 0,5', 'Xác suất dự đoán'],
               loc='lower center', ncol=3, frameon=False, fontsize=11, bbox_to_anchor=(.5, -.02))
    fig.tight_layout(rect=[0, .07, 1, 1]); fig.savefig(OUT+fname); plt.close(fig)
    print('  ', fname)

waterfall('LogisticRegression', 'S3_shap_waterfall_LogisticRegression.png')
waterfall('RandomForest', 'S4_shap_waterfall_RandomForest.png')

# ---------------------------------------------------------------- minh hoa du bao
fc = pd.read_csv(R+'vinmec_nested_forecast_perpatient.csv')
def exam(fname, pats=('BN01', 'BN10')):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.2))
    for ri, k in enumerate(pats):
        for ci, (ch, ser) in enumerate([('CAR-T', SER_C), ('B-cell', SER_B)]):
            a = axes[ri, ci]
            hx = [d for d in VDAYS if d <= 30 and ser[k][d] == ser[k][d]]
            hy = [ser[k][d] for d in hx]
            a.plot(range(len(hx)), hy, '-o', color='#3F3F3F', lw=1.6, ms=5,
                   label='Lịch sử đến D30')
            xs = {30: len(hx)-1, 60: len(hx), 90: len(hx)+1}
            g = fc[(fc.pid == k) & (fc.ch == ch)]
            for col, cl, mk, lb in [('locf', BLUE, 'D', 'LOCF'),
                                    ('trend', GREEN, '^', 'Xu hướng trung vị'),
                                    ('scope', ORANGE, 's', 'SCOPE')]:
                px = [xs[30]]+[xs[int(d)] for d in g.day]
                # thang log khong ve duoc gia tri <= 0; moc xu huong co the am sau khi doi nguoc
                py = [ser[k][30]]+[(float(np.expm1(v)) if np.expm1(v) > 0 else np.nan) for v in g[col]]
                a.plot(px, py, '--', marker=mk, color=cl, lw=1.5, ms=6, label=lb)
            tx = [xs[int(d)] for d in g.day]; ty = [float(np.expm1(v)) for v in g['true']]
            a.plot(tx, ty, '*', color='black', ms=14, ls='none', label='Thực tế D60, D90')
            a.axvline(xs[30], ls=':', color='#555555', lw=1.2)
            a.set_yscale('log')
            def _lg(v, p):
                if v <= 0: return ''
                t = f'{v:g}' if v >= 1 else f'{v:.10f}'.rstrip('0')
                return t.replace('.', ',')
            a.yaxis.set_major_formatter(FuncFormatter(_lg))
            a.yaxis.set_minor_formatter(FuncFormatter(lambda v, p: ''))
            a.set_xticks(list(range(len(hx)))+[xs[60], xs[90]])
            a.set_xticklabels([f'D{int(d) if d==int(d) else d}' for d in hx]+['D60', 'D90'],
                              fontsize=10)
            a.set_title(f'{k} · {ch} (cells/$\\mu$L, thang log)', fontsize=12, fontweight='bold')
            a.grid(alpha=.22, lw=.6)
            for s in ['top', 'right']: a.spines[s].set_visible(False)
            if ri == 0 and ci == 0:
                a.legend(fontsize=9.5, frameon=False, loc='upper left', ncol=1)
    fig.tight_layout(); fig.savefig(OUT+fname); plt.close(fig)
    print('  ', fname)
exam('F2_tn2_examples.png')
print('XONG')
