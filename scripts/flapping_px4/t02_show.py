"""Aggregate diagnostics only. Figures use no flight identifiers."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from t02_data import TMP,OUT,save
from t02_stats import strata


def diagnostics():
    x = pd.read_parquet(TMP/'motion.parquet')
    g = x[x.clock=='source']
    drive = pd.read_parquet(TMP/'calibrated.parquet')
    checks = pd.read_parquet(TMP/'closure.parquet')
    rows,sites,closure = [],[],[]
    for (clk,h),a in x.groupby(['clock','family']):
        for name,b in strata(a,h,False):
            if h.startswith('pair') or b.empty:
                continue
            cols = 'pStart pEnd p roll r course side height q pitch front tas climb vzInt derivInt'.split()
            rec = dict(clock=clk,h=h,group=name,n=len(b),history=b.context.sum(),position=b.posOK.sum(),
                       rate=b.rateOK.sum(),attitude=b.attOK.sum(),**b[cols].mean().to_dict())
            rows.append(rec)
            if h=='500' and name in ['diff','small']:
                for date,ids in [('all',b.index),*[(d,z.index) for d,z in b.groupby('date')]]:
                    c = checks[(checks.clock==clk)&checks['index'].isin(ids)]
                    closure.append(dict(clock=clk,group=name,date=date,n=len(c),maxRateGap=c.wGap.max(),maxAttGap=c.qGap.max(),
                                        **{k+'MAE':c[k].abs().mean() for k in ['error','rollError','eulerError']},
                                        **{k+'P90':c[k].abs().quantile(.9) for k in ['error','rollError','eulerError']}))
    save(pd.DataFrame(rows),'observations')
    save(pd.DataFrame(closure),'closure')
    for h,target in [('500','diff'),('1000','motor')]:
        for site in ['8.7','9.25']:
            a = g[(g.family==h)&g[site]]
            b = a[a.labels.str.contains(target+'[+-]')]
            sites.append(dict(ms=h,site=site,allStarts=len(a),history=a.context.sum(),target=len(b),
                              targetHistory=b.context.sum(),drive=b.eligible.sum(),pastHall=b.phase0.count(),mechanical=0,replay=0))
    save(pd.DataFrame(sites),'admission')
    phase = []
    for (h,day),a in g[g.pair.notna()].groupby(['family','date']):
        diff = a.phase0.mul(a.sideID).groupby(a.pair).sum(min_count=2)
        delta = np.angle(np.exp(2j*np.pi*diff.dropna()))*180/np.pi
        phase.append(dict(h=h,date=day,n=len(diff),both=len(delta),angle_deg='|'.join(f'{z:.2f}' for z in delta)))
    save(pd.DataFrame(phase),'pair_phase')
    rows = []
    for (clk,h),a in drive.groupby(['clock','family']):
        if h.startswith('pair'):
            continue
        for name,b in strata(a,h,True):
            if len(b):
                rows.append(dict(clock=clk,h=h,group=name,n=len(b),bias=b.consistency.mean(),mae=b.consistency.abs().mean(),
                                 p90=b.consistency.abs().quantile(.9),limitH=b.D1HLimit.mean(),limitU=b.D1ULimit.mean(),
                                 lead_ms=(b.score-b.t).mean()/1000,duration_ms=(b.stop-b.score).mean()/1000))
    save(pd.DataFrame(rows),'integral')
    return g


def lateral(g):
    curve = pd.read_parquet(TMP/'curves.parquet')
    df = curve.join(g[['key','date','labels','diff_mean']],on='id')
    df['group'] = np.where(df.labels=='small','small',np.where(df.diff_mean>0,'diff+','diff-'))
    cols = ['p','roll','r','course','side','height']
    for col in cols:
        if col!='p':
            zero = df[df.ms==0].set_index(['id','align'])[col]
            df[col] -= zero.reindex(pd.MultiIndex.from_frame(df[['id','align']])).values
    fig,axes = plt.subplots(4,2,figsize=(10,9),sharex=True,layout='constrained')
    for j,align in enumerate(['decision','action']):
        a = df[df['align']==align]
        for name,b in a.groupby('group'):
            avg = b.groupby(['ms','date','key'])[cols].mean().groupby(level=[0,1]).mean().groupby(level=0).mean()
            for ax,col in zip(axes[:,j],['p','roll','r']):
                ax.plot(avg.index,avg[col],label=name)
            axes[-1,j].plot(avg.index,b.groupby('ms').size(),label=name)
        axes[0,j].set_title('Decision' if not j else 'First sustained action (retrospective)')
        axes[0,j].legend()
        axes[-1,j].set_xlabel('ms')
        for ax,label in zip(axes[:,j],['p (rad/s)','roll change (deg)','r change (rad/s)','windows']):
            ax.axvline(0,ls=':',color='grey')
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
    fig.savefig(OUT/'lateral.png',dpi=140)


def plots():
    d = pd.read_csv(OUT/'drive.csv')
    ext = pd.read_csv(OUT/'extension.csv')
    x = pd.read_csv(OUT/'motion.csv')
    fig,axes = plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for ax,y,unit in zip(axes.flat,['terminal','turn','rad','circle'],['Hz','turns','unwrapped rad','wrapped rad']):
        g = pd.concat([d,ext]).query("clock=='source' and group=='motor' and y==@y").set_index('h')
        for model in ['D0','D1H','D1U','D2H','D2U']:
            line, = ax.plot([.2,.5,1],g.loc[['1000at200','1000at500','1000'],model],'.-',label=model)
            ax.plot([1,2],g.loc[['1000at1000','1000at2000'],model],'--',color=line.get_color())
        ax.set(xlabel='s',ylabel='MAE, '+unit)
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8,ncol=2)
    fig.suptitle('1 s motor group | dashed segments use common 2 s support')
    fig.savefig(OUT/'drive.png',dpi=150)
    fig,axes = plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for row,tag,group,cols in zip(axes,['500','1000'],['diff','motor'],[['p','roll','r'],['q','pitch','front']]):
        times = [100,200,500] if tag=='500' else [200,500,1000]
        for ax,y in zip(row,cols):
            g = x.query("clock=='source' and group==@group and y==@y").set_index('h')
            for m in ['H','U']:
                ax.plot(times,g.loc[[tag+'at'+str(t) for t in times[:-1]]+[tag],m],'.-',label=m)
            ax.set(xlabel='ms',ylabel=y+' MAE',title=group)
            ax.grid(alpha=.2)
            ax.legend()
    fig.savefig(OUT/'nested.png',dpi=140)


if __name__=='__main__':
    lateral(diagnostics())
    plots()
