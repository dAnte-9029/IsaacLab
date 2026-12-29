from functools import lru_cache
from itertools import product
from register import np,pd


@lru_cache(None)
def draws(n):
    rng = np.random.default_rng(20261226)
    return rng.integers(n,size=(4000,n)),np.array(list(product(range(n),repeat=n)))


def balanced(x):
    return x.groupby(['day','key']).mean(numeric_only=True).groupby('day').mean()


def pair(frame,tag,metric,ref,test,base,new,case='shared'):
    z = frame[['day','key']].copy()
    z['b'],z['x'] = np.array(base),np.array(new)
    z['ma'],z['mb'] = abs(z.b),abs(z.x)
    z['gain'] = z.ma-z.mb
    assert np.isfinite(z.gain).all()
    meta = dict(layer=tag,metric=metric,ref=ref,test=test,case=case)
    result,daily,remove = [],[],[]
    counts = z.groupby('day').key.nunique()
    for scope,q in [('all',z),('multi',z[z.day.isin(counts[counts>=2].index)])]:
        if q.empty:
            continue
        d = balanced(q)
        n = len(d)
        value = d.mean()
        v = d.gain.values
        loo = (v.sum()-v)/(n-1) if n>1 else np.full(n,np.nan)
        ci,exact = [np.percentile(v[j].mean(1),[2.5,97.5]) for j in draws(n)]
        if scope=='all':
            for day,a,drop in zip(d.index,d.to_dict('records'),loo):
                daily.append(dict(meta,day=day,flights=counts[day],windows=sum(q.day==day),drop=drop,**a))
        lost = []
        for (day,key),g in q.groupby(['day','key']):
            k = counts[day]
            after = (d.gain.sum()-d.at[day,'gain'])
            fixed = (after+(k*d.at[day,'gain']-g.gain.mean())/(k-1))/n if k>1 else after/(n-1) if n>1 else np.nan
            change = scope=='multi' and k==2
            revised = (after/(n-1) if n>1 else np.nan) if change else fixed
            lost.extend([fixed,revised])
            if metric in ['D','J'] and tag in ('S','R'):
                remove.append(dict(meta,scope=scope,day=day,fixed=fixed,revised=revised,
                                   dropDay=change or k==1))
        status = 0
        if n>=4 and sum(v>0)>n/2 and min(loo)>0 and min(ci[0],exact[0])>0:
            status = 1
        if n>=4 and sum(v<0)>n/2 and max(loo)<0 and max(ci[1],exact[1])<0:
            status = -1
        worst = q.iloc[q.gain.argmin()]
        result.append(dict(meta,scope=scope,days=n,windows=len(q),flights=q.key.nunique(),
                           **value.to_dict(),pct=100*value.gain/value.ma if value.ma>1e-10 else np.nan,
                           p90b=np.percentile(q.ma,90),p90x=np.percentile(q.mb,90),
                           wins=sum(v>0),looMin=min(loo),looMax=max(loo),flightMin=min(lost),
                           flightMax=max(lost),low=ci[0],high=ci[1],exactLow=exact[0],exactHigh=exact[1],
                           stable=status,worstDay=worst.day,worst=worst.gain,worstBase=worst.b,worstNew=worst.x))
    return result,daily,remove


def tables(z,raw):
    results,daily,remove = [],[],[]
    def emit(*args):
        a,b,c = pair(*args)
        results.extend(a)
        daily.extend(b)
        remove.extend(c)
    ph,info,measures,axes,angles,seams = unpack(z,raw)
    for name,g in ph.groupby('name'):
        for tag,f in [('S',g),('R',g[g.R])]:
            if tag=='S' and (name.startswith('E') or name.endswith('pure')):
                continue
            emit(f,tag,name,'C','L',f.base,f.new)
            if name.startswith('E') and f.zero.notna().all():
                emit(f,tag,name+'zero','zero','slope',f.obs,f.obs-f.b*f.dt)
            if f.pointC.notna().all():
                emit(f,tag,name+'point','C','L',f.pointC,f.pointL)
    for k in ['0','1']:
        emit(info,'S','bothThin'+k,'C','L',abs(info.obs*0)+abs(ph[ph.name=='Dthin'+k].obs.values),
             abs(ph[ph.name=='Dthin'+k].obs.values)-info['thinGain'+k].values)
    common = measures[measures.case=='shared']
    for metric in ['J','J480','B','Q','star','late','change','raw','inc','jump']:
        x = common.pivot(index='i',columns='name',values=metric).dropna()
        tag = 'B' if metric=='B' else 'S'
        f = z.loc[x.index]
        for ref,test in [('H','I'),('hold','init'),('H','C'),('I','C'),('C','L'),('H','L'),
                         ('Hc','L'),('Cc','Lc'),('Hc','Lc'),('hold','L'),('zero','L')]:
            emit(f,tag,metric,ref,test,x[ref],x[test])
        if metric in ('J','B','Q','raw','star'):
            for (case,k),a in measures[measures.case!='shared'].groupby(['case','name']):
                emit(f,tag,metric,k,'L',a.set_index('i').loc[x.index,metric],x.L,case)
    return results,daily,remove,(ph,info,measures,axes,angles,seams)


def unpack(z,raw):
    out = [[] for _ in range(6)]
    for i,(ph,info,*rest) in raw.items():
        meta = dict(i=i,day=z.at[i,'day'],key=z.at[i,'key'],R=z.at[i,'R'])
        sets = [[dict(name=k,b=info['b'],**a) for k,a in ph.items()],[info],*rest]
        for dst,src in zip(out,sets):
            dst.extend(dict(meta,**a) for a in src)
    return tuple(pd.DataFrame(g) for g in out)
