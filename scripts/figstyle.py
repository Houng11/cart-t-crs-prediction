"""Kiểu chữ chung cho các hình vẽ bằng script: Latin Modern Roman (font mặc định của LaTeX)."""
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FuncFormatter

for f in glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf") + \
         glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/lm/lmroman10-*.otf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Latin Modern Roman", "mathtext.fontset": "cm", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
INK = "#000000"
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
def comma(x, nd=2): return f"{x:.{nd}f}".replace(".", ",")
