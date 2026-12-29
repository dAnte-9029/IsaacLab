"""All public tables use anonymous aggregates. Resample paired dates once per size."""
from functools import lru_cache
from archive import OUT,np,pd,counts

def save(x,name):
    assert set(x.columns).isdisjoint({'key','i','flight','t'})
    x.to_csv(OUT/(name+'.csv'),index=False,float_format='%.7g',mode='x')

def daily(x,keys,cols):
    return x.groupby(keys+['day','key'])[cols].mean().groupby(level=list(range(len(keys)+1))).mean()

@lru_cache(None)
def draws(n):
    return np.random.default_rng(20261226).integers(n,size=(4000,n))

def paired(x):
    n=len(x)
    omit=(x.sum()-x)/(n-1)
    lo,hi=np.percentile(x[draws(n)].mean(1),[2.5,97.5])
    return dict(positive=int((x>0).sum()),loo=omit.min(),looMax=omit.max(),lo=lo,hi=hi,
                stable=n>=4 and (x>0).mean()>.5 and omit.min()>0 and lo>0)

def compare(m):
    stats=[]
    days=[]
    for (w,t),g in m.groupby(['wind','span']):
        metrics=['Q','pitch','noY','raw','inc','delta','afterCut']
        if t in ['B','J']: metrics+=['mean','H','Hd']
        if t not in ['100','200','500','late','second','B','J']: continue
        for col in metrics:
            p=g.pivot(index=['day','key','i'],columns='method',values=col).abs()
            if col in ['H','Hd']:
                p['zero']=g[g.method=='G'].set_index(['day','key','i'])['zero' if col=='H' else 'zeroD']
            a=p.groupby(level=[0,1]).mean()
            b=a.groupby(level=0).mean()
            dense=a.groupby(level=0).size()>=2
            pairs=[('G',k) for k in p if k!='G']
            pairs+=[(k,j) for k in ['direct','cont'] for j in ['P','M','G']]
            pairs+=[('Z','P'),('Zd','Pd'),('Zc','Pc'),('M','P'),('mu','M')]
            if 'zero' in p: pairs+=[('zero',k) for k in ['P','direct','Pd']]
            for base,k in pairs:
                v=b[base]-b[k]
                row=dict(wind=w,span=t,metric=col,base=base,method=k)
                for scope,mask in [('all',dense|True),('dense',dense)]:
                    h=b[mask]
                    old=h[base].mean()
                    gain=v[mask].mean()
                    stats.append(dict(row,scope=scope,days=len(h),baseMAE=old,MAE=h[k].mean(),
                                      gain=gain,pct=gain*100/old if old>1e-10 else np.nan,
                                      **paired(v[mask].values)))
                if base=='G' and k in ['G','Z','P','M','direct','cont','F']:
                    for day in b.index:
                        days.append(dict(row,day=day,G=b.loc[day,base],MAE=b.loc[day,k],
                                         gain=v[day],omit=v.drop(day).mean()))
    return pd.DataFrame(stats),pd.DataFrame(days)

def summary(z):
    keys=['scope','group','wind','span','method']
    cols='Q pitch noY raw inc delta mean H amp zero Hd zeroD adjusted afterCut cut jump level shift offset'.split()
    b=daily(z.assign(**{c:z[c].abs() for c in cols}),keys,cols)
    agg=b.groupby(level=list(range(len(keys)))).mean()
    groups=z.groupby(keys)
    meta=groups.agg(n=('i','size'),flights=('key','nunique'),days=('day','nunique'))
    p90=z.assign(**{c:z[c].abs() for c in cols[:8]}).groupby(keys)[cols[:8]].quantile(.9)
    return meta.join(agg).join(p90.add_suffix('90')).reset_index()

def command(c):
    keys=['group','wind','rud','pair','ms','method']
    cols=[a+b for a in ['Q','pitch','delta'] for b in ['gain','resp','mag','reverse','end']]
    cmd=['motor','common','diff','rudder']
    a=c.copy()
    for k in cmd: a[k]=a[k].abs()
    b=daily(a,keys,cols+cmd+['pre']).groupby(level=list(range(len(keys)))).mean()
    b=b.join(a.groupby(keys).agg(n=('i','size'),preN=('pre',lambda s:(s>1e-10).sum())))
    save(b.reset_index(),'commands')
    u=c[(c.ms==500)&(c.group=='mixed')]
    signed=[]
    for k,pair in zip(cmd,['0M','M4','M4','M4']):
        h=u[(u.pair==pair)&(u[k]!=0)].copy()
        h['sign']=np.sign(h[k])
        h['channel']=k
        signed.append(h)
    h=pd.concat(signed)
    keys=['wind','rud','method','channel','sign']
    g=daily(h,keys,cols).groupby(level=list(range(len(keys)))).mean()
    save(g.join(h.groupby(keys).size().rename('n')).reset_index(),'signs')

def export(z,c,s):
    d=z[~z.discovery].copy()
    hist=d[d.history]
    m=hist[hist.group=='mixed']
    print('mixed',counts(m.drop_duplicates('i')))
    complete=hist[hist.beat]
    main=pd.concat([hist.assign(scope='common'),d.assign(scope='fallback'),
                    complete.assign(scope='both')])
    select=main[(main.scope=='common')|main.method.isin('G P Z M F direct cont mu hold'.split())]
    totals=summary(select)
    stats,days=compare(m)
    fields='Q directTerm carry new pitch rollTerm Y closure adjusted mean cut jump level shift offset m residual m100 h100 rho100 m200 h200 rho200 mall hall rhoall duration start end turns phaseSpan mean129'.split()
    h=hist[hist.method.isin('G Z P F M direct cont hold mu Pc Zc Fc'.split())]
    keys=['group','wind','span','method']
    signed=daily(h,keys,fields).groupby(level=[0,1,2,3]).mean()
    g=d[(d.method=='G')&d.span.isin(['100','200','500'])].copy()
    g['population']='all'
    g=pd.concat([g,g[g.history].assign(population='common')])
    keys=['population','group','wind','span']
    cols='forward right climb roll yaw p r'.split()
    prot=daily(g.assign(**{k:g[k].abs() for k in cols}),keys,cols).groupby(level=[0,1,2,3]).mean()
    prot=prot.join(g.astype({'leave':int,'fail':int}).groupby(keys).agg(
        leave=('leave','sum'),fail=('fail','sum'),n=('i','size')))
    cuts=m.drop_duplicates('i')[['alpha','freq']].median()
    print('thresholds',cuts)
    slices=[]
    for k in ['phase','alpha','freq','slip']:
        h=m[m[k].notna() & m.method.isin(['G','P','M','Z','direct','cont']) &
            m.span.isin(['200','500','B','J'])].copy()
        h['level']=(h[k]>=cuts[k]).astype(int) if k in cuts else h[k]
        h['variable']=k
        slices.append(h)
    h=pd.concat(slices)
    keys=['wind','variable','level','span','method']
    cols=['Q','pitch','raw','mean','H']
    slices=daily(h.assign(**{k:h[k].abs() for k in cols}),keys,cols).groupby(level=list(range(5))).mean()
    slices=slices.join(h.groupby(keys).agg(n=('i','size'),days=('day','nunique'),flights=('key','nunique')))
    dailyG=daily(m[m.method=='G'],['wind','span'],fields).reset_index()
    worst=[]
    for (wind,t),b in m[m.span.isin(['200','500','B','J'])].groupby(['wind','span']):
        for metric in (['Q','pitch','raw'] if t.isdigit() else ['H','mean']):
            a=b.pivot(index=['day','phase','i'],columns='method',values=metric)
            for k in ['G','P','M','Z','direct','cont','F']:
                delta=a.G.abs()-a[k].abs()
                ix=delta.idxmin() if k!='G' else a.G.abs().idxmax()
                worst.append(dict(wind=wind,span=t,metric=metric,method=k,day=ix[0],quadrant=ix[1],
                                  G=a.at[ix,'G'],X=a.at[ix,k],gain=delta[ix],maxAbs=a[k].abs().max()))
    cases=z[z.case & (z.method=='G')][['day','wind','span','Q','pitch','Y','rollTerm','closure',
        'directTerm','carry','new','mean','adjusted','H','amp','zero','start','end']]
    coverage=[]
    for (disc,k),b in s.groupby(['discovery','group']):
        for name,mask in [('all',b.history|True),('history',b.history),('B',b.beat),('both',b.history&b.beat)]:
            for day,v in [('all',b[mask]),*b[mask].groupby('day')]:
                n,f,daysN=counts(v)
                coverage.append(dict(discovery=disc,group=k,support=name,day=day,n=n,flights=f,days=daysN))
    for frame,name in [(totals,'scores'),(stats,'paired'),(days,'daily'),(dailyG,'signed_days'),
                       (signed.reset_index(),'components'),(prot.reset_index(),'protection'),
                       (slices.reset_index(),'strata'),(pd.DataFrame(worst),'worst'),
                       (cases,'discovery'),(pd.DataFrame(coverage),'coverage')]:
        save(frame,name)
    command(c)
