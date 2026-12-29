"""Only aggregate rows leave memory. Positive gain means lower loss."""
from bounds import np,pd,weights,layers,counts,save,stability,SPANS,sufficient,C7

PAIRS = [('H','S'),('A','H'),('A','M'),('H','M'),('A','F'),('H','F'),('S','F')]
G = [('G0','GM'),('GM','G4'),('G0','G4')]


def days(t,v):
    return pd.Series(v,index=t.index).groupby([t.day,t.key]).mean().groupby(level=0).mean()


def pair(t,a,b):
    w = weights(t)
    gain = abs(a)-abs(b)
    base,end,B = w@abs(a),w@abs(b),w@abs(a-b)
    v = days(t,gain)
    assert abs(v.mean()-(base-end))<1e-11
    return dict(base=base,end=end,gain=base-end,relative=1-end/base if base>1e-10 else None,
                B=B,bound=B/base if base>1e-10 else None,eta=(base-end)/B if B>1e-10 else None,
                **stability(v.values))


def classify(r,d,er,ed):
    if abs(d)<=ed:
        return 'unresolved'
    if abs(r)<=er:
        return 'noResidual'
    if r*d<0:
        return 'wrong'
    if abs(d)<=abs(r):
        return 'correct'
    return 'cross' if abs(d)<2*abs(r) else 'over'


def detail(m,df,sig):
    y = df[df.span=='500'].pivot(index='idx',columns='name',values='star')
    x = m.join(sig).copy()
    x['r'] = -y.H
    x['gm'] = -y.GM
    x.loc[~x['hist'],['d','mag','absInt']] = 0
    assert abs(x.d-(y.S-y.H).loc[x.index]).max()<1e-11
    x['gain'] = abs(x.r)-abs(x.r-x.d)
    assert (abs(x.gain)<=x.mag+1e-12).all()
    x['class'] = [classify(a,b,c,d) for a,b,c,d in zip(x.r,x.d,x.er,x.eps)]
    x['oracle'] = abs(x.r)-abs(abs(x.r)-x.mag)
    x['simple'] = abs(x.r)-abs(x.r-x.mag*x.si)
    x['adv'] = x.gain-x.simple
    x['hit'] = (x.d*x.r>0).astype(float)
    x['hitI'] = (x.si*x.r>0).astype(float)
    return x


def directions(x):
    signs,classes,contrast,daily,worst = [],[],[],[],[]
    for case,label,t in layers(x):
        if label.startswith(('fallback','motor')) or (label.endswith('S') and len(t)==len(x[(x.case==case)&x['hist']])):
            continue
        meta = dict(case=case,layer=label)
        w = weights(t)
        h = t[t.clear&(abs(t.r)>t.er)]
        if len(h):
            wh = weights(h)
            for field,v,u in [('hit',h,h.hit-h.hitI),('gain',t,t.adv)]:
                signs.append(dict(meta,metric=field,**counts(v),enough=len(sufficient(v)),
                                  G=wh@h.hit if field=='hit' else w@t.gain,
                                  simple=wh@h.hitI if field=='hit' else w@t.simple,
                                  advantage=weights(v)@u,**stability(days(v,u).values)))
        if label not in ('all','plus','minus','area+','area-','opposed'):
            continue
        for name,r in [('H',t.r),('GM',t.gm)]:
            signs.append(dict(meta,metric=name,**counts(t),residual=w@r,aligned=w@(r*t.d>0),
                              cross=w@((r*t.d>0)&(t.mag>abs(r))),G=w@(abs(r)-abs(r-t.d)),
                              fixedPositive=w@abs(r-t.mag),fixedNegative=w@abs(r+t.mag),
                              baseline=w@abs(r),oracle=w@(abs(r)-abs(abs(r)-t.mag))))
        for k,u in t.groupby('class'):
            v = w.loc[u.index]
            classes.append(dict(meta,kind=k,**counts(u),weight=v.sum(),response=v@u.mag,net=v@u.gain))
        for day,u in t.groupby('day'):
            v = weights(u)
            daily.append(dict(meta,day=day,**counts(u),base=v@abs(u.r),end=v@abs(u.r-u.d),
                              d=v@u.d,B=v@u.mag,gain=v@u.gain,r=v@u.r,gm=v@u.gm,adv=v@u.adv))
        if label!='all':
            continue
        bad = t.loc[t.gain.idxmin()]
        worst.append(dict(case=case,base90=np.percentile(abs(t.r),90),end90=np.percentile(abs(t.r-t.d),90),
                          worstEnd=abs(t.r-t.d).max(),loss90=np.percentile(-t.gain,90),
                          worstLoss=-bad.gain,peak=bad.peak,kind=bad['class'],residual=bad.r,d=bad.d,
                          absInt=bad.absInt,shift=w@t['shift'],maxShift=t['shift'].max(),maxEr=t.er.max()))
        for day,u in t.groupby('day'):
            a,b = [u[u.peak==s].groupby('key')[['r','gm','d']].mean() for s in [1,-1]]
            rows = [i-j for k,i in a.iterrows() for l,j in b.iterrows() if k!=l]
            if rows:
                f = pd.DataFrame(rows)
                contrast.append(dict(case=case,day=day,pairs=len(f),**f.mean().to_dict(),
                                     gain=(abs(f.r)-abs(f.r-f.d)).mean(),
                                     gmGain=(abs(f.gm)-abs(f.gm-f.d)).mean()))
    return dict(direction=signs,classes=classes,contrast=contrast,daily=daily,worst=worst)


def comparisons(x,df):
    rows = []
    wide = {k:t.set_index(['idx','name']).unstack() for k,t in df.groupby('span')}
    for case,label,t in layers(x):
        if label.endswith('S') or label=='motor':
            continue
        for span,y in wide.items():
            if label!='all' and span!='500':
                continue
            pairs = [('H','S'),('Hc','Sc')]
            if label=='all':
                pairs = PAIRS+[(a+'c',b+'c') for a,b in PAIRS]+G
            elif label in ['plus','minus']:
                pairs += [('GM','G4')]
            for a,b in pairs:
                metrics = ['Q','star']
                if label=='all' and a in ['H','Hc'] and b in ['S','Sc']:
                    metrics += ['reset','delta','raw','inc','rawMAE','incMAE']
                    if span=='500':
                        metrics += ['pitch','pure','noY','meanDiff','post','anchor','coarse']
                for k in metrics:
                    i,j = y[k,a].loc[t.index],y[k,b].loc[t.index]
                    rows.append(dict(case=case,layer=label,span=span,pair=a+'-'+b,metric=k,
                                     **counts(t),**pair(t,i,j)))
    return rows


def aggregate(df,axes):
    segments,multi = [],[]
    for (case,group,span,name),t in df[df.history].groupby(['case','group','span','name']):
        if group!='mixed' and (span!='500' or name not in ['H','S','Hc','Sc','GM','G4']):
            continue
        w = weights(t)
        row = dict(case=case,group=group,span=span,name=name)
        for k in ['Q','star','delta','reset','pitch','pure','noY','projection','yawTerm','closure','meanDiff']:
            if k in t and t[k].notna().all():
                row[k] = w@abs(t[k])
                row[k+'Bias'] = w@t[k]
        for k in ['raw','inc','rawBias','incBias','rawMAE','incMAE']:
            row[k] = w@t[k]
        segments.append(row)
    for (case,group),u in axes.groupby(['case','group']):
        t = u[u.name=='GM'].set_index('idx')
        for a,b in G:
            for k in 'forward right climb roll yaw pitch p r q raw leave fail'.split():
                i,j = [u[u.name==name].set_index('idx')[k].astype(float) for name in [a,b]]
                extra = {}
                if k in ['leave','fail']:
                    extra = dict(old=int(i.sum()),new=int(((j>0)&(i==0)).sum()),removed=int(((i>0)&(j==0)).sum()))
                multi.append(dict(case=case,group=group,pair=a+'-'+b,metric=k,**extra,**pair(t,i,j)))
    return dict(segments=segments,multiaxis=multi)


def summarize(m,df,axes,sig):
    x = detail(m,df,sig)
    return directions(x)|aggregate(df,axes)|dict(paired=comparisons(x,df))


def supplementary(m,df,axes):
    """Additional daily diagnostics on the same paired scores, without archive access."""
    support,contrasts,guards = [],[],[]
    for case,c in m[m['hist']].groupby('case'):
        for day,t in c.groupby('day'):
            support.append(dict(case=case,day=day,**counts(t),
                                bothSigns=sum(v['common']['reversals']>0 for v in t.channels),
                                conflict=sum(t.peak!=t.si),unresolved=sum(~t.clear),
                                zeroWave=sum(t.absInt==0),cancelled=sum((t.absInt>0)&(t.mag<=t.eps)),
                                digitalOnly=sum(any(v['first']!=v['digital'] for v in f.values()) for f in t.channels),
                                maxEps=t.eps.max(),minMag=t.mag.min(),maxQuad=t.quad.max()))
            y = df[(df.span=='500')&(df.idx.isin(t.index))].set_index(['idx','name']).unstack()
            w = weights(t)
            for a,b in [('H','S'),('Hc','Sc')]+G:
                row = dict(case=case,day=day,pair=a+'-'+b)
                for metric in ['Q','star','raw','inc','pitch','noY']:
                    row[metric] = w@(abs(y[metric,a].loc[t.index])-abs(y[metric,b].loc[t.index]))
                guards.append(row)
    for (case,group),u in axes.groupby(['case','group']):
        t = u[u.name=='GM'].set_index('idx')
        ok = sufficient(t)
        if len(ok)==len(t.day.unique()) or not len(ok):
            continue
        t = t[t.day.isin(ok)]
        for a,b in G:
            for k in 'forward right climb roll yaw pitch p r q raw leave fail'.split():
                i,j = [u[u.name==name].set_index('idx')[k].loc[t.index].astype(float) for name in [a,b]]
                contrasts.append(dict(case=case,group=group,pair=a+'-'+b,metric=k,**counts(t),**pair(t,i,j)))
    extra = dict(resolution=support,guards=guards)
    if contrasts:
        extra['auxiliary']=contrasts
    return extra
