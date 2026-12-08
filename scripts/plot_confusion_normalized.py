"""Ma trận nhầm lẫn gộp 160 dự đoán, ghi tỷ lệ theo hàng thực tế (mỗi hàng cộng bằng 1).

Đọc ma trận đã lưu, không chạy lại mô hình:
  results/03_crs/tables/confusion_pooled.csv            -> M2_confusion_pooled.png (4 mô hình + Prior)
  results/05_scope/tables/tn1_confusion_pooled.csv      -> T1_confusion_pooled.png (SCOPE-CRS)
  results/06_scope_response/tables/confusion_pooled.csv -> R2_confusion_pooled.png
  và CRS6_confusion_pooled.png (4 mô hình + SCOPE-CRS + Prior) cho slide.
Chạy: python scripts/plot_confusion_normalized.py [thư mục ảnh slide]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from figstyle import plt, comma, INK

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "report/latex/Images"
IMG.mkdir(parents=True, exist_ok=True)
SLIDE = Path(sys.argv[1]) if len(sys.argv) > 1 else None
CRS = ["Không CRS", "Có CRS"]
RESP = ["CR", "Không CR"]

def panel(ax, row, labels, title, show_y):
    tn, fp, fn, tp = row
    cnt = np.array([[tn, fp], [fn, tp]], float)
    rate = cnt / cnt.sum(axis=1, keepdims=True)
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, comma(rate[i, j]), ha="center", va="center", fontsize=17,
                    color="white" if rate[i, j] > 0.6 else INK)
    ax.set_xticks([0, 1], [l.replace(" ", "\n", 1) for l in labels]); ax.set_yticks([0, 1], labels if show_y else ["", ""])
    ax.set_title(title, fontsize=14, pad=8)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0, labelsize=12)

def grid(items, labels, ncol, fname, dirs):
    nrow = int(np.ceil(len(items) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol + 1.0, 3.5 * nrow), squeeze=False)
    for k, ax in enumerate(axes.flat):
        if k >= len(items): ax.axis("off"); continue
        title, row = items[k]
        panel(ax, row, labels, title, show_y=(k % ncol == 0))
        if k % ncol == 0: ax.set_ylabel("Thực tế", fontsize=13, labelpad=8)
        if k // ncol == nrow - 1 or k + ncol >= len(items): ax.set_xlabel("Dự đoán", fontsize=13, labelpad=6)
    fig.subplots_adjust(wspace=0.45, hspace=0.55)
    for d in dirs:
        fig.savefig(Path(d) / fname, bbox_inches="tight", facecolor="white")
    plt.close(fig)

cm = pd.read_csv(ROOT / "results/03_crs/tables/confusion_pooled.csv", encoding="utf-8-sig").set_index("model")
t = pd.read_csv(ROOT / "results/05_scope/tables/tn1_confusion_pooled.csv", encoding="utf-8-sig", index_col=0).to_numpy()
scope = (t[0, 0], t[0, 1], t[1, 0], t[1, 1])
four = [(m, tuple(cm.loc[m, ["TN", "FP", "FN", "TP"]])) for m in ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]]
prior = ("Prior", tuple(cm.loc["Prior", ["TN", "FP", "FN", "TP"]]))

grid(four + [prior], CRS, 3, "M2_confusion_pooled.png", [IMG, ROOT / "results/03_crs/figures"])
grid([("SCOPE-CRS", scope)], CRS, 1, "T1_confusion_pooled.png", [IMG, ROOT / "results/05_scope/figures"])
cr = pd.read_csv(ROOT / "results/06_scope_response/tables/confusion_pooled.csv", encoding="utf-8-sig").set_index("model")
grid([(m, tuple(cr.loc[m, ["TN", "FP", "FN", "TP"]])) for m in ["SCOPE-Response", "LR-B", "LR-CAR-T"]], RESP, 3,
     "R2_confusion_pooled.png", [IMG, ROOT / "results/06_scope_response/figures"])
if SLIDE:
    grid(four + [("SCOPE-CRS", scope), prior], CRS, 3, "CRS6_confusion_pooled.png", [SLIDE])
print("ok")
