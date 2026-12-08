"""Biểu đồ cột ngang Macro F1 và F1 lớp dương cho Bảng 6.2 (CRS) và Bảng 6.5 (đáp ứng D90).

Số liệu tính từ ma trận nhầm lẫn gộp 160 dự đoán đã lưu trong results/, không chạy lại mô hình.
Chạy: python scripts/plot_f1_bars.py <thư mục Images của báo cáo>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from figstyle import plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "report/latex/Images"
OUT.mkdir(parents=True, exist_ok=True)
C_MACRO, C_F1, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"


def scores(tn, fp, fn, tp):
    f1 = 2 * tp / (2 * tp + fp + fn)
    f1_0 = 2 * tn / (2 * tn + fn + fp)
    return (f1 + f1_0) / 2, f1


def crs_table():
    cm = pd.read_csv(ROOT / "results/03_crs/tables/confusion_pooled.csv", encoding="utf-8-sig").set_index("model")
    s = pd.read_csv(ROOT / "results/05_scope/tables/tn1_confusion_pooled.csv", encoding="utf-8-sig", index_col=0)
    cm.loc["SCOPE-CRS"] = [s.iloc[0, 0], s.iloc[0, 1], s.iloc[1, 0], s.iloc[1, 1]]
    order = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost", "SCOPE-CRS", "Prior"]
    return cm.loc[order]


def response_table():
    cm = pd.read_csv(ROOT / "results/06_scope_response/tables/confusion_pooled.csv", encoding="utf-8-sig").set_index("model")
    return cm.loc[["SCOPE-Response", "LR-B", "LR-CAR-T"]]


def draw(cm, f1_label, fname, separate_last=False):
    rows = [(name, *scores(r.TN, r.FP, r.FN, r.TP)) for name, r in cm.iterrows()]
    n = len(rows)
    fig, ax = plt.subplots(figsize=(9, 0.62 * n + 1.3))
    h = 0.36
    for i, (name, macro, f1) in enumerate(rows):
        y = n - 1 - i
        ax.barh(y + h / 2 + 0.01, macro, height=h, color=C_MACRO, label="Macro F1" if i == 0 else None)
        ax.barh(y - h / 2 - 0.01, f1, height=h, color=C_F1, label=f1_label if i == 0 else None)
        for v, dy in [(macro, h / 2 + 0.01), (f1, -h / 2 - 0.01)]:
            ax.text(v + 0.01, y + dy, f"{v:.3f}".replace(".", ","), va="center", fontsize=10, color=INK)
    if separate_last:
        ax.axhline(0.5, color=MUTED, lw=0.8)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0", "0,2", "0,4", "0,6", "0,8", "1"])
    ax.set_xlabel("Giá trị chỉ số")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=200)
    plt.close(fig)
    return rows


if __name__ == "__main__":
    print(draw(crs_table(), "F1 CRS", "T1_f1_bars.png", separate_last=True))
    print(draw(response_table(), "F1 không CR", "R2_f1_bars.png"))
