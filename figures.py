"""Publication figures generated exclusively from machine-produced tables."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = '#20384E'
TEAL = '#007F77'
GOLD = '#B55C20'
GREY = '#657688'
COLORS = [TEAL, GOLD]


def plots(root):
    root=Path(root)
    out=root/'figures'
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#B0BDC6','axes.labelcolor':INK,'axes.titlecolor':INK,
        'text.color':INK,'xtick.color':INK,'ytick.color':INK,'svg.fonttype':'none',
        'svg.hashsalt':'DJDR_FGU','axes.titleweight':'bold','axes.titlepad':10})
    pooled=pd.read_csv(root/'pooled.csv')
    a=pooled.query("day==56 and regime=='independent' and arm=='unit'")
    cohorts=sorted(a.cohort.unique())
    n=len(cohorts)
    def finish(fig,name):
        fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.15)
        fig.savefig(out/(name+'.svg'),bbox_inches='tight',pad_inches=.15,metadata={'Date':None})
        plt.close(fig)
    fig,axes=plt.subplots(n,2,figsize=(10,3.3*n+.5),layout='constrained',squeeze=False)
    for i,co in enumerate(cohorts):
        for j,rule in enumerate(['fixed','quota']):
            ax=axes[i,j]
            for p,label,c,marker in [('oldest','Oldest',GOLD,'^'),('guarded','Guarded',TEAL,'o'),('oracle','Oracle',GREY,'s')]:
                d=a.query('cohort==@co and rule==@rule and policy==@p').sort_values('budget')
                ax.plot(d.budget,d.DDR,color=c,marker=marker,ms=4,lw=1.8,label=label)
            ax.grid(axis='y',alpha=.2)
            ax.set(title=co+'  /  '+('Fixed threshold' if not j else 'Top-K'),xlabel='Refresh budget (units)',
                   ylabel='Disagreement (%)',xticks=range(6),ylim=(0,None))
            ax.legend(frameon=False,fontsize=9)
    finish(fig,'01_budget')
    t=pd.read_csv(root/'tests.csv')
    fig,axes=plt.subplots(1,n,figsize=(5*n+2,5.3),layout='constrained',squeeze=False,sharex=True)
    ids=['pair','cubic','risk','shift','screen','budget','fixed_old','quota_old']
    labels=['Pair vs additive, B2','Cubic vs pair, B3','Risk penalty, B3','Shift fallback, B3',
            'Validation screen, B3','Budget 3 vs 2','Fixed vs oldest, B2','Top-K vs oldest, B2']
    for i,co in enumerate(cohorts):
        ax=axes[0,i]
        df=t[t.cohort==co].set_index('contrast').loc[ids]
        ax.axvline(0,ls='--',color=GREY,lw=1)
        for k,(_,r) in enumerate(df.iterrows()):
            c=TEAL if r.holm_p<.05 and r.effect_pp>0 else GOLD if r.holm_p<.05 else GREY
            ax.plot([r.mc_lo,r.mc_hi],[k,k],color=c,lw=2.3)
            ax.plot(r.effect_pp,k,'s' if r.constant else 'o',color=c,ms=6)
        ax.set(yticks=range(len(ids)),yticklabels=labels if i==0 else [],title=co,
               ylim=(len(ids)-.4,-.6),xlabel='Reduction in disagreement (pp)')
        ax.grid(axis='x',alpha=.16)
    fig.suptitle('Paired effects and pointwise 95% t intervals across delay draws',fontsize=12)
    fig.supxlabel('Colour indicates Holm-adjusted p < 0.05. Squares mark constant contrasts.',fontsize=9)
    finish(fig,'02_effects')
    df=pd.read_csv(root/'capacity.csv')
    fig,axes=plt.subplots(1,3,figsize=(11,3.65),layout='constrained')
    for ax,field,title in zip(axes,['alert_percent','recall','F1'],['Alerts (%)','Withdrawal recall','F1']):
        for i,co in enumerate(cohorts):
            q=df[df.cohort==co].pivot(index='seed',columns='rule',values=field)[['fixed','quota_same','quota']]
            xx=np.arange(3)+(i-(n-1)/2)*.24
            ax.scatter(np.repeat(xx,len(q)),q.to_numpy().T.ravel(),s=18,alpha=.45,color=COLORS[i])
            ax.plot(xx,q.mean(),marker='D',ms=5,lw=1.6,color=COLORS[i],label=co)
        ax.set_xticks(range(3),['Fixed','Same feeds\nTop-K','Joint\nTop-K'])
        ax.set_title(title)
        ax.grid(axis='y',alpha=.22)
        if field=='alert_percent':
            ax.axhline(100*json.loads((root/"protocol.json").read_text())["rate"],
                       ls=':',lw=1,color=GREY)
            ax.legend(frameon=False,fontsize=8,loc='lower right')
    fig.suptitle('Day 56, budget 2: split estimates and their means',fontsize=12)
    finish(fig,'03_capacity')
    df=pd.read_csv(root/'shift_by_module.csv')
    fig,axes=plt.subplots(1,n,figsize=(5*n+1,3.6),layout='constrained',squeeze=False)
    for i,co in enumerate(cohorts):
        ax=axes[0,i]
        q=df[df.cohort==co].groupby('module')[['numeric_rate','novel']].mean()
        ax.bar(q.index,q.numeric_rate*100,color=TEAL,width=.65)
        for j,novel in enumerate(q.novel):
            if novel:
                ax.text(j,111,'New',ha='center',va='top',color=GOLD,fontweight='bold',fontsize=9)
        ax.set(ylim=(0,115),ylabel='Numeric shift flags (%)',title=co)
        ax.grid(axis='y',alpha=.18)
    fig.suptitle('Numeric shift and unseen modules are recorded separately',fontsize=12)
    finish(fig,'04_shift')
    df=pd.read_csv(root/'stability.csv').query("budget==2 and policy in ['none','oldest','guarded']")
    fig,axes=plt.subplots(1,n,figsize=(5*n+1,3.7),layout='constrained',squeeze=False)
    for i,co in enumerate(cohorts):
        ax=axes[0,i]
        for p,label,c in [('none','No refresh',GREY),('oldest','Oldest',GOLD),('guarded','Guarded',TEAL)]:
            q=df[(df.cohort==co)&(df.policy==p)&(df.rule=='quota')].groupby('day').flip_pct.mean()
            ax.plot(q.index,q.values,marker='o',color=c,label=label)
        ax.set(title=co,xticks=[28,56,84],xlabel='Decision day',ylabel='Pairwise alert flips (%)',ylim=(0,None))
        ax.legend(frameon=False,fontsize=8)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Decision stability across independent delay draws at quota, budget 2',fontsize=12)
    finish(fig,'05_stability')
    df=pd.read_csv(root/'seed_metrics.csv').query("day==56 and budget==2 and arm=='unit' and policy in ['oldest','guarded']")
    fig,axes=plt.subplots(1,n,figsize=(5*n+1,3.8),layout='constrained',squeeze=False)
    for i,co in enumerate(cohorts):
        ax=axes[0,i]
        q=df[df.cohort==co].pivot(index=['rule','regime','seed'],columns='policy',values='DDR')
        gap=(q.oldest-q.guarded).groupby(['rule','regime']).mean().unstack()
        for j,rule in enumerate(['fixed','quota']):
            ax.bar(np.arange(3)+(j-.5)*.35,gap.loc[rule,['independent','common','mixed']],
                   width=.33,color=COLORS[j],label=['Fixed','Top-K'][j])
        ax.set(xticks=range(3),xticklabels=['Independent','Common','Mixed'],title=co,
               ylabel='Oldest minus guarded (pp)')
        ax.axhline(0,color=GREY,lw=1)
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle('Sensitivity to the delay regime at day 56 and budget 2',fontsize=12)
    finish(fig,'06_regimes')
    df=pd.read_csv(root/'sensitivity.csv').query("budget==3 and rule=='fixed'")
    fig,axes=plt.subplots(n,2,figsize=(10,3*n+.45),layout='constrained',squeeze=False)
    for i,co in enumerate(cohorts):
        for j,(param,ref,label) in enumerate([('robust_lambda',.5,'Risk penalty before routing'),
                                             ('shift_percentile',95,'Historical shift percentile')]):
            ax=axes[i,j]
            q=df[(df.cohort==co)&(df.parameter==param)].pivot(index='seed',columns='value',values='DDR')
            rel=q.sub(q[ref],axis=0)
            ax.axhline(0,color=GREY,ls='--',lw=1)
            ax.plot(q.columns,rel.T,color=GREY,alpha=.35,lw=1)
            ax.plot(q.columns,rel.mean(),marker='o',color=COLORS[i],lw=2)
            ax.set(title=co+'  /  '+label,xticks=q.columns,ylabel='Change in DDR (pp)')
            ax.grid(axis='y',alpha=.18)
    fig.suptitle('Day 56, budget 3: split changes and means relative to 0.5 and 95, respectively',fontsize=11)
    finish(fig,'07_sensitivity')
