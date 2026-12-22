import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def apply_style(base=11):
    plt.rcParams.update({
        'font.family':'serif',
        'font.serif':['Liberation Serif','DejaVu Serif'],
        'mathtext.fontset':'stix',
        'font.size':base,
        'axes.titlesize':base, 'axes.labelsize':base-1,
        'legend.fontsize':base-2, 'xtick.labelsize':base-2, 'ytick.labelsize':base-2,
        'axes.titlelocation':'left', 'axes.titleweight':'normal', 'axes.titlepad':8,
        'axes.edgecolor':'black', 'axes.linewidth':0.9,
        'xtick.color':'black','ytick.color':'black','text.color':'black',
        'xtick.direction':'out','ytick.direction':'out',
        'legend.frameon':False,
        'figure.dpi':120, 'savefig.dpi':400, 'savefig.bbox':'tight',
        'pdf.fonttype':42, 'ps.fonttype':42,
    })

# one colour per model, kept identical across every figure
COL = {'LogisticRegression':'#1f77b4','DecisionTree':'#e07b00','RandomForest':'#c0392b',
       'XGBoost':'#2e7d32','SCOPE':'#6a3d9a','Prior':'black'}
LS  = {'LogisticRegression':'-','DecisionTree':'--','RandomForest':'-',
       'XGBoost':'-.','SCOPE':(0,(3,1,1,1)),'Prior':':'}
LW  = {'LogisticRegression':1.5,'DecisionTree':1.5,'RandomForest':2.4,
       'XGBoost':1.5,'SCOPE':1.7,'Prior':1.1}
LAB = {'LogisticRegression':'Logistic Regression','DecisionTree':'Decision Tree',
       'RandomForest':'Random Forest','XGBoost':'XGBoost','SCOPE':'SCOPE','Prior':'Prior'}

from matplotlib.ticker import FuncFormatter
_vn = FuncFormatter(lambda v,_: f'{v:.1f}'.replace('.',','))

def roc_axes(ax):
    ax.plot([0,1],[0,1],color='black',lw=0.8,ls=(0,(4,4)),zorder=1)
    ax.set_xlim(-0.02,1.02); ax.set_ylim(-0.02,1.02); ax.set_aspect('equal')
    ax.set_xticks([0,.2,.4,.6,.8,1]); ax.set_yticks([0,.2,.4,.6,.8,1])
    ax.xaxis.set_major_formatter(_vn); ax.yaxis.set_major_formatter(_vn)
    ax.grid(True,lw=0.4,ls=':',color='black',alpha=0.25)
    ax.set_axisbelow(True)
    for s in ('top','right'): ax.spines[s].set_visible(False)
