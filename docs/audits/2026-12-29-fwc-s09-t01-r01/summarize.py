"""Only anonymous day-level summaries leave memory."""
from census import np,pd,save
from statistics9 import balanced


def distribution(x):
    return dict(n=len(x),mean=x.mean(),minimum=x.min(),median=x.median(),
                maximum=x.max(),absMean=abs(x).mean(),absP90=abs(x).quantile(.9),absMax=abs(x).max())


def write(out,z,result,daily,remove,frames):
    ph,info,me,axes,ang,seams = frames
    res = pd.DataFrame(result)
    res.loc[res.gain.abs()<1e-12,['pct','stable']] = np.nan
    keep = (res.case=='shared') | (res.metric.isin(['J','B','Q','raw','star']))
    save(out,'paired',res[keep])
    day = pd.DataFrame(daily)
    main = day.metric.isin('D E Ezero Dpure Epure Epurezero J Q raw late change star B'.split())
    save(out,'daily',day[main & ((day.case=='shared') | (day.metric=='J'))])
    drops = pd.DataFrame(remove)
    a = drops[(drops.case=='shared') & drops.test.isin(['L','I','init','Lc'])]
    save(out,'deletion',a.groupby(['layer','metric','ref','test','scope','day']).agg(
        n=('fixed','size'),low=('fixed','min'),high=('fixed','max'),revisedLow=('revised','min'),
        revisedHigh=('revised','max'),dropDay=('dropDay','sum')).reset_index())
    rows = []
    for x,cols in [(ang,['pitch','pure','closure']),(axes,['speed','climb','roll','yaw'])]:
        for (case,k),g in x.groupby(['case','name']):
            row = dict(case=case,name=k)
            if 'fail' in g:
                row.update(leave=g.leave.sum(),fail=g.fail.sum())
            for col in cols:
                a = balanced(g[['day','key',col]].assign(value=g[col].abs()))
                row[col] = a.value.mean()
                row[col+'90'] = abs(g[col]).quantile(.9)
            rows.append(row)
    save(out,'axes',pd.DataFrame(rows).groupby(['case','name']).first().reset_index())
    details = []
    def stats(tag,col,x):
        details.append(dict(group=tag,field=col,**distribution(x)))
    for col in info.columns.drop(['key','day','i','R','quadrant','reverse','opp']):
        stats('S',col,info[col])
        stats('R',col,info[info.R][col])
    for k,g in me[me.case=='shared'].groupby('name'):
        for col in ['jump','split','coarse','star','Q','raw','inc','J','late','change']:
            stats(k,col,g[col])
        stats(k,'J480-J',g.J480-g.J)
    for name,g in ph.groupby('name'):
        if name.startswith('E') or name.endswith('pure'):
            g = g[g.R]
        for col in ['coverage','dt','mass','obs','C','L']:
            if g[col].notna().all():
                stats(name,col,g[col])
    wide = ph.pivot(index='i',columns='name',values='gain')
    for name in ['D480','D240','Dpub','Dthin0','Dthin1']:
        stats(name,'gain-D',wide[name]-wide.D)
    save(out,'diagnostics',details)
    rows = []
    seams['order'] = seams.groupby(['i','name']).cumcount()+1
    for k,g in seams.groupby('name'):
        for j in [0,*sorted(g.order.unique())]:
            f = g if j==0 else g[g.order==j]
            for col in ['pos','left','right','jump','adjacent','localRMSE']:
                rows.append(dict(name=k,crossing=j,field=col,**distribution(f[col])))
    save(out,'seams',rows)
    x = info.copy()
    x['direction'] = np.select([x.pred*x.obs==0,x.pred*x.obs<0,abs(x.pred)>abs(x.obs)],
                               ['zero','wrong','over'],default='under')
    x['sign'] = np.sign(x.b)
    x['full'] = x.rawPair>=1-1e-12
    x['oppositeQ'] = (wide.D1*wide.D2<0).reindex(x.i).values
    x['badDouble'] = abs(x.pred)>=2*abs(x.obs)
    assert np.array_equal(x.gain>0,(x.pred*x.obs>0)&~x.badDouble)
    weights = 1/(x.groupby('key').gain.transform('size')*x.groupby('day').key.transform('nunique')*x.day.nunique())
    x['contributionD'] = x.gain*weights
    rows = []
    for col in ['direction','quadrant','sign','opp','reverse','full','oppositeQ','badDouble']:
        for val,g in x.groupby(col):
            worst = g.loc[g.gain.idxmin()]
            rows.append(dict(field=col,value=val,n=len(g),flights=g.key.nunique(),days=g.day.nunique(),
                             wins=sum(g.gain>0),contribution=g.contributionD.sum(),mean=g.gain.mean(),
                             medianSpread=g.spread.median(),motorMedian=g.motor.median(),
                             worst=worst.gain,worstDay=worst.day,obs=worst.obs,pred=worst.pred,
                             b=worst.b,motor=worst.motor,reversal=worst.reverse))
    save(out,'groups',rows)
