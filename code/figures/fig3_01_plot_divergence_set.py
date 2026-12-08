# -*- coding: utf-8 -*-
"""Fig. 3: classifier disagreement on the target-domain divergence set.

a predicted host labels, b subtype composition and within-subtype divergence,
c annual divergence rate, d divergence-set definition. The aggregate counts are
listed below and ship as results/figure_source_data/Fig3_divergence_summary.csv.

Run: python code/figures/fig3_01_plot_divergence_set.py [--out DIR]
Dependencies: matplotlib and numpy.
"""
import os
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter

ROOT = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = Path(ROOT) / "outputs" / "fig3"

# Aggregate counts of the manuscript panel.
N_HUMAN, N_ERR, N_TRIALS = 5800, 1584, 5
N_PRED = N_ERR * N_TRIALS
PRED = {'Baseline': {'Human': 860, 'Swine': 7048, 'Avian': 12},
        'RPMASANLE': {'Human': 7790, 'Swine': 122, 'Avian': 8}}
CLASS_ORDER = ['Human', 'Swine', 'Avian']
YEARS = [2022, 2023, 2024, 2025, 2026]
N_HUMAN_YEAR = [1031, 1001, 1424, 2093, 251]
N_ERR_YEAR = [105, 276, 434, 720, 49]
POOL = {'H1N1': 2573, 'H3N2': 3220, 'Other': 7}
ERRSUB = {'H1N1': 1547, 'H3N2': 36, 'Other': 1}
SUB_ORDER = ['H1N1', 'H3N2', 'Other']
N_BASE_WRONG_ALL, N_FULL_CORRECT_ALL = 969, 1481

INK, SOFT, RULE = '#1B2A3A', '#64748B', '#DCE3EA'
BASE_COL, FULL_COL = '#9AA5B1', '#C71919'
LINE_COL = '#DD8452'
CLASS_COL = {'Human': '#6B8EC4', 'Swine': '#42949E', 'Avian': '#7E6BAA'}
SUB_COL = {'H1N1': '#3C5488', 'H3N2': '#A9BEE0', 'Other': '#E0E5EE'}

def wilson(e, n, z=1.96):
    p = e / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1-p) / n + z*z / (4*n*n)) / denominator
    return 100 * (centre-half), 100 * (centre+half)

def validate():
    assert all(sum(v.values()) == N_PRED for v in PRED.values())
    assert sum(POOL.values()) == sum(N_HUMAN_YEAR) == N_HUMAN
    assert sum(ERRSUB.values()) == sum(N_ERR_YEAR) == N_ERR
    assert round(100 * PRED['Baseline']['Swine']/N_PRED, 1) == 89.0
    assert round(100 * PRED['RPMASANLE']['Human']/N_PRED, 1) == 98.4
    assert round(100 * ERRSUB['H1N1']/N_ERR, 1) == 97.7
    assert round(100 * POOL['H1N1']/N_HUMAN, 1) == 44.4
    assert round(100 * N_ERR/N_HUMAN, 1) == 27.3
    assert round(100 * N_BASE_WRONG_ALL/N_ERR, 1) == 61.2
    assert round(100 * N_FULL_CORRECT_ALL/N_ERR, 1) == 93.5
    assert [round(100*e/n, 1) for e,n in zip(N_ERR_YEAR,N_HUMAN_YEAR)] == [10.2,27.6,30.5,34.4,19.5]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    validate()

    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica','Arial','DejaVu Sans'],
        'font.size': 6, 'axes.labelsize': 6.9, 'xtick.labelsize': 6.8,
        'ytick.labelsize': 6.8, 'axes.linewidth': .65,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.major.width': .65, 'ytick.major.width': .65,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'legend.frameon': False,
    })
    width, height = 180, 153
    fig = plt.figure(figsize=(width/25.4, height/25.4), facecolor='white')
    def axis(x, y, w, h):
        return fig.add_axes([x/width, y/height, w/width, h/height])
    def text_mm(x, y, label, **kwargs):
        return fig.text(x/width, y/height, label, **kwargs)
    def title(x, y, letter, label):
        text_mm(x-5.3,y,letter,fontsize=10,fontweight='bold',color='black',va='baseline')
        text_mm(x,y,label,fontsize=7.6,fontweight='bold',color=INK,va='baseline')

    # a: compact paired rows, with minor classes explicitly listed below.
    a = axis(12,88,73,49)
    a.set(xlim=(0,100), ylim=(-.83,1.50))
    a.set_yticks([])
    a.spines['left'].set_visible(False)
    a.spines['bottom'].set_color(RULE)
    a.set_xticks([0,25,50,75,100])
    a.tick_params(axis='x',colors=SOFT,labelsize=5.8)
    a.set_xlabel('Predictions (%)',fontsize=6.2,labelpad=3,color=SOFT)
    for y,config in [(1.15,'Baseline'),(.05,'RPMASANLE')]:
        counts=PRED[config]
        a.text(0,y+.235,config,fontsize=7.0,color=INK,fontweight='bold',va='bottom')
        left=0
        smaller=[]
        for host in CLASS_ORDER:
            proportion=100*counts[host]/N_PRED
            a.barh(y,proportion,left=left,height=.40,color=CLASS_COL[host],
                   edgecolor='white',linewidth=.6)
            if proportion>=24:
                a.text(left+proportion/2,y+.073,host,ha='center',va='center',
                       fontsize=6.6,color='white',fontweight='bold')
                a.text(left+proportion/2,y-.083,f'{counts[host]:,} ({proportion:.1f}%)',
                       ha='center',va='center',fontsize=6.0,color='white')
            else:
                smaller.append(f'{host}: {counts[host]:,} ({proportion:.1f}%)')
            left+=proportion
        a.text(0,y-.265,'   |   '.join(smaller),fontsize=6.0,color=SOFT,va='top')
    a.text(0,-.76,f'{N_ERR:,} sequences \u00d7 {N_TRIALS} model trials\n'
                 f'{N_PRED:,} predictions per model',fontsize=6.0,color=SOFT,
                 va='bottom',linespacing=1.4)
    title(12,145,'a','Predicted hosts in the divergence set')

    # b: two aligned blocks with a reserved gap between them.
    b1=axis(103,110,72,31)
    b1.set(xlim=(0,100),ylim=(-.90,1.70))
    b1.axis('off')
    for y,counts,label in [(1.12,POOL,'Target human (n = 5,800)'),
                          (-.02,ERRSUB,'Divergence set (n = 1,584)')]:
        total=sum(counts.values())
        b1.text(0,y+.34,label,fontsize=7.0,fontweight='bold',color=INK,va='bottom')
        left=0
        smaller=[]
        for subtype in SUB_ORDER:
            proportion=100*counts[subtype]/total
            b1.barh(y,proportion,left=left,height=.56,color=SUB_COL[subtype],
                    edgecolor='white',linewidth=.55)
            if proportion>=24:
                fg='white'
                b1.text(left+proportion/2,y+.115,subtype,ha='center',va='center',
                        fontsize=6.6,color=fg,fontweight='bold')
                b1.text(left+proportion/2,y-.125,f'{counts[subtype]:,} ({proportion:.1f}%)',
                        ha='center',va='center',fontsize=6.0,color=fg)
            else:
                smaller.append(f'{subtype}: {counts[subtype]:,} ({proportion:.1f}%)')
            left+=proportion
        b1.text(0,y-.38,'   |   '.join(smaller),fontsize=6.0,color=SOFT,va='top')
    title(103,145,'b','Subtype composition and divergence')
    # The panel title already names the composition.
    text_mm(103,110.5,'Other: H1N2, H5N1, H9N2 and H10N3',fontsize=6.0,color=SOFT)
    text_mm(103,105.5,'Within-subtype divergence',fontsize=7.6,fontweight='bold',color=INK)
    b2=axis(103,87,72,16.6)
    rates=[100*ERRSUB[subtype]/POOL[subtype] for subtype in SUB_ORDER]
    b2.bar(range(3),rates,width=.53,color=[SUB_COL[s] for s in SUB_ORDER],
           edgecolor='white',linewidth=.5,zorder=3)
    for i,rate in enumerate(rates):
        b2.text(i,rate+2.3,f'{rate:.1f}%',ha='center',va='bottom',fontsize=6.5,fontweight='bold',color=INK)
    b2.set(xlim=(-.55,2.55),ylim=(0,74),yticks=[0,20,40,60],
           ylabel='Divergence rate (%)',xticks=np.arange(3),
           xticklabels=[f'{subtype}\n{ERRSUB[subtype]:,}/{POOL[subtype]:,}' for subtype in SUB_ORDER])
    b2.tick_params(axis='both',labelsize=6.8,colors=SOFT)
    b2.yaxis.label.set_color(INK)
    b2.set_axisbelow(True)
    b2.grid(axis='y',color=RULE,lw=.45,ls=(0,(3,3)))
    text_mm(103,76.5,'Counts: divergence set / target human',fontsize=6.0,color=SOFT)

    # c: full column width; point annotations are placed beyond the CI ends.
    c=axis(12,22,73,43)
    rate=np.array([100*e/n for e,n in zip(N_ERR_YEAR,N_HUMAN_YEAR)])
    interval=np.array([wilson(e,n) for e,n in zip(N_ERR_YEAR,N_HUMAN_YEAR)])
    lower=rate-interval[:,0]
    upper=interval[:,1]-rate
    c.axvspan(3.5,4.45,color='#F0F2F5',linewidth=0,zorder=0)
    c.fill_between(np.arange(4),interval[:4,0],interval[:4,1],
                   color=LINE_COL,alpha=.12,linewidth=0,zorder=1)
    c.errorbar(np.arange(4),rate[:4],yerr=[lower[:4],upper[:4]],fmt='o-',
               color=LINE_COL,mfc='white',mec=LINE_COL,mew=1.3,ms=4.4,lw=1.6,
               elinewidth=1.1,capsize=2.2,capthick=1.3,zorder=3)
    c.plot([3,4],rate[3:],color=LINE_COL,lw=1.2,ls=(0,(4,2)),zorder=2)
    c.errorbar([4],[rate[4]],yerr=[[lower[4]],[upper[4]]],fmt='o',
               color=LINE_COL,mfc='white',mec=LINE_COL,mew=1.3,ms=4.4,elinewidth=1.0,
               capsize=2.2,capthick=1.3,zorder=3)
    for i in range(5):
        if i in (0,4):
            y=interval[i,0]-1.4
            va='top'
        else:
            y=interval[i,1]+1.5
            va='bottom'
        c.text(i,y,f'{rate[i]:.1f}%'+('*' if i==4 else ''),ha='center',va=va,
               fontsize=6.4,fontweight='bold',color=SOFT if i==4 else LINE_COL)
    c.set(xlim=(-.42,4.45),ylim=(0,43),yticks=[0,10,20,30,40],
          xticks=np.arange(5),xticklabels=[f'{year}\n{n:,}' for year,n in zip(YEARS,N_HUMAN_YEAR)],
          ylabel='Divergence rate (%)',xlabel='Sampling year (target human n)')
    c.set_axisbelow(True)
    c.tick_params(axis='both',labelsize=6.8,colors=SOFT,length=2.6,width=.8)
    for spine in ('left','bottom'):
        c.spines[spine].set_linewidth(.9)
        c.spines[spine].set_color(RULE)
    c.yaxis.label.set_color(INK)
    c.xaxis.label.set_color(INK)
    c.xaxis.label.set_fontsize(6.6)
    c.grid(axis='y',color=RULE,lw=.6,ls=(0,(3,3)))
    title(12,72,'c','Yearly divergence rate')
    text_mm(12,67.8,'Error bars and band: Wilson 95% CI',fontsize=5.4,color=SOFT)
    text_mm(12,7.5,'*2026: partial year (Jan-Apr); excluded from trend interpretation.',
            fontsize=5.6,color=SOFT)

    # d: wider conditions, an explicit AND node, and separated flow arrows.
    d=axis(103,19,72,43)  # set-definition flow, kept clear of the footnote below
    d.set(xlim=(0,1),ylim=(0,1))
    d.axis('off')
    def chip(cx,cy,w,h,face,edge=RULE):
        d.add_patch(FancyBboxPatch((cx-w/2,cy-h/2),w,h,
                    boxstyle='round,pad=0,rounding_size=0.022',
                    facecolor=face,edgecolor=edge,linewidth=.9,zorder=2))
    def arrow(x0,y0,x1,y1):
        d.annotate('',xy=(x1,y1),xytext=(x0,y0),
            arrowprops=dict(arrowstyle='-|>',color=SOFT,lw=1.0,
                            mutation_scale=7,shrinkA=0,shrinkB=0),zorder=1)
    chip(.5,.89,.66,.22,'#F4F6F9')  # top box: counts centred vertically
    d.text(.5,.9235,'Target human sequences',fontsize=6.4,color=INK,ha='center',va='center')
    d.text(.5,.8485,'n = 5,800',fontsize=6.8,fontweight='bold',color=INK,ha='center',va='center')
    for cx,name,status,col in [(.24,'Baseline','Incorrect',BASE_COL),
                               (.76,'RPMASANLE','Correct',FULL_COL)]:
        chip(cx,.545,.46,.26,'white')  # second tier, one trial row per box
        d.text(cx,.625,name,fontsize=5.2,color=INK,ha='center',va='center')
        d.text(cx,.552,status+' in \u22653 of 5 trials',fontsize=5.4,color=SOFT,ha='center',va='center')
        square=.036
        for j in range(5):
            d.add_patch(plt.Rectangle((cx+(j-2)*.062-square/2,.467-square/2),
                         square,square,facecolor=col if j<3 else 'white',
                         edgecolor=col,linewidth=.8,zorder=3))
    arrow(.38,.774,.24,.683)
    arrow(.62,.774,.76,.683)
    # The condition counts are independent tallies over the same five trials.
    arrow(.24,.407,.40,.298)
    arrow(.76,.407,.60,.298)
    chip(.5,.155,.76,.25,'#3C5488','#3C5488')
    d.text(.5,.229,'Divergence set',fontsize=6.4,fontweight='bold',color='white',ha='center',va='center')
    d.text(.5,.153,'n = 1,584 (27.3%)',fontsize=6.2,color='white',ha='center',va='center')
    d.text(.5,.074,'AND: both criteria must hold',fontsize=5.4,color='#C9D2E6',style='italic',ha='center',va='center')
    # Existing statistics align with c's lower annotation area.
    text_mm(103,12.2,'969 (61.2%): Baseline incorrect in all five trials',
            fontsize=5.5,color=SOFT)
    text_mm(103,7.5,'1,481 (93.5%): RPMASANLE correct in all five trials',
            fontsize=5.5,color=SOFT)
    title(103,72,'d','Divergence-set definition')
    text_mm(103,67.8,'Conditions are counted separately; both thresholds must hold.',
            fontsize=5.4,color=SOFT)

    for ax in (b2,c):
        ax.xaxis.label.set_linespacing(1.4)
        for tick in ax.get_xticklabels():
            tick.set_linespacing(1.4)
    fig.canvas.draw()
    stem=out/'Fig3_divergence_final_style'
    for ext,kwargs in [('pdf',{}),('svg',{}),('png',{'dpi':600}),('tiff',{'dpi':600,'pil_kwargs':{'compression':'tiff_lzw'}})]:
        fig.savefig(str(stem)+'.'+ext,facecolor='white',**kwargs)
    fig.savefig(out/'Fig3_final_style_preview.png',dpi=230,facecolor='white')
    plt.close(fig)
    values={'N_HUMAN':N_HUMAN,'N_ERR':N_ERR,'N_TRIALS':N_TRIALS,'PRED':PRED,
      'YEARS':YEARS,'N_HUMAN_YEAR':N_HUMAN_YEAR,'N_ERR_YEAR':N_ERR_YEAR,
      'POOL':POOL,'ERRSUB':ERRSUB,'N_BASE_WRONG_ALL':N_BASE_WRONG_ALL,
      'N_FULL_CORRECT_ALL':N_FULL_CORRECT_ALL,'wilson_z':1.96,
      'source':'Aggregate counts as reported in the manuscript; model predictions are not re-evaluated here.'}
    (out/'Fig3_final_style_values.json').write_text(json.dumps(values,indent=2),encoding='utf-8')
    print(f'Wrote Fig. 3 to: {out}')

if __name__=='__main__':
    main()
