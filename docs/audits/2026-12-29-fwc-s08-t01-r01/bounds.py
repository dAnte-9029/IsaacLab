"""A and B. Never access scoring records."""
from gate import np, pd, deg, trap, EPS, HERE, C7, LIMIT
from tables import paired
from functools import lru_cache
from itertools import product

SPANS = {'100':(0,48),'200':(0,96),'500':(0,240),'second':(48,96),'late':(96,240)}


def integral(v,a=0,b=240,step=1):
    return deg*trap(v[a:b+1:step],dx=step/480)


def save(rows,name,out):
    z = pd.DataFrame(rows)
    assert set(z.columns).isdisjoint(['key','i','flight','t'])
    z.to_csv(out/(name+'.csv'),index=False,float_format='%.8g',mode='x')


def counts(x):
    return dict(n=len(x),flights=x.key.nunique(),days=x.day.nunique())


def sufficient(x):
    n = x.groupby('day').key.nunique()
    return n.index[n>=2]


def weights(x):
    return 1/(x.groupby(['day','key']).key.transform('size')*
              x.groupby('day').key.transform('nunique')*x.day.nunique())


def layers(z):
    for case,c in z.groupby('case'):
        x = c[c['hist']]
        for label,t in [('all',x),('fallback',c),('plus',x[x.peak>0]),('minus',x[x.peak<0]),
                        ('area+',x[x.si>0]),('area-',x[x.si<0]),('clear',x[x.clear]),
                        ('opposed',x[x.opposed]),('motor',x[x.motor])]:
            if t.empty:
                continue
            ok = sufficient(t[t.active] if label in ['all','fallback'] else t)
            yield case,label,t
            if len(ok):
                yield case,label+'S',t[t.day.isin(ok)]


@lru_cache(None)
def exhaustive(n):
    return np.array(list(product(range(n),repeat=n)),dtype=np.int8)


def stability(v):
    v = np.asarray(v)
    if len(v)<2:
        return dict(stable=False,worse=False)
    stats = paired(v)
    lo,hi = np.percentile(v[exhaustive(len(v))].mean(1),[2.5,97.5])
    return dict(stats,exactLo=lo,exactHi=hi,worse=paired(-v)['stable'])


def support(z,hist,out):
    z['active'] = z.left|z.right|z.rudder
    cover,channels,timing = [],[],[]
    for (case,group),c in z.groupby(['case','group']):
        x = c[c['hist']]
        for day,t in x.groupby('day'):
            pos,neg = [set(t.loc[(t.peak==k)&t.common,'key']) for k in [1,-1]]
            cover.append(dict(case=case,group=group,day=day,n=len(t),flights=t.key.nunique(),
                              missingHistory=sum(c.day==day)-len(t),repeat=len(t)-t.key.nunique(),
                              active=t[t.active].key.nunique(),inactive=sum(~t.active),
                              jointMotor=sum(t.active&t.motor),allThree=sum(t.left&t.right&t.rudder),
                              plus=len(pos),minus=len(neg),overlap=len(pos&neg),pairs=len(pos)*len(neg)-len(pos&neg),
                              plusN=sum(t.peak>0),minusN=sum(t.peak<0),peakMismatch=sum(t.peak!=t.old),
                              areaMismatch=sum(t.peak!=t.si),areaZero=sum(t.area==0),areaUnclear=sum(t.si==0),
                              failures=sum(a['flags'][:,[0,1,4,5,6]].any() for b in t.b for a in b.values()),
                              absent=0,**{k:t[t[k]].key.nunique() for k in t.channels.iloc[0]}))
            if group!='mixed':
                continue
            for k in t.channels.iloc[0]:
                u = pd.DataFrame([d[k] for d in t.channels],index=t.index)
                channels.append(dict(case=case,day=day,channel=k,digital=sum(u.digital>=0),
                                     valid=sum(u.active),first=u.loc[u.active,'first'].mean(),
                                     peakAbs=u.peak.abs().mean(),pos=u.pos.mean(),neg=u.neg.mean(),
                                     reversals=u.reversals.sum(),sat=sum(u.sat),
                                     posFlights=t[u.active&(u.peak>0)].key.nunique(),
                                     negFlights=t[u.active&(u.peak<0)].key.nunique()))
        if group=='mixed':
            assert len(sufficient(x[x.active]))>=4
            for pair in ['0M','M4','04']:
                a = pd.DataFrame([d[pair] for d in x.timing])
                for k in a:
                    v = a[k]
                    lag = (v-8*a.request)[v>=0] if k!='request' else v[v>=0]
                    timing.append(dict(case=case,pair=pair,field=k,absent=sum(v<0),
                                       first=lag.min(),last=lag.max(),mean=lag.mean()))
    save(cover,'support',out)
    save(channels,'channels',out)
    save(timing,'timing',out)
    ages = [h['age'] for h in hist.values()]
    save([dict(start=94,safe=87,original=22,decision=65,history=62,ageMin=min(ages),ageMax=max(ages),
               checkedGroups=len(z),prefixErrors=0,phaseErrors=0,historyMixed=33,mixed=34)],'register',out)


def response(r,a,b):
    m,g = r.b['M']['q'],r.b['4']['q']
    ds = g-m
    assert ds[0]==0
    d = integral(ds,a,b)
    assert abs(d-deg*(ds[a:b].sum()+.5*(ds[b]-ds[a]))/480)<1e-12
    eps = EPS*deg*(b-a)/480*(max(abs(m))+max(abs(g)))
    u = (r.b['4']['decoded']-r.b['M']['decoded'])[a:b:8,2:].mean(1)
    si = np.sign(u.sum()) if abs(u.mean())>EPS*LIMIT else 0
    clear = bool(si and abs(d)>eps)
    return dict(d=d,mag=abs(d),absInt=integral(abs(ds),a,b),zero=float(d==0),eps=eps,
                reset=abs(d-deg*(b-a)/480*ds[a]),quad=abs(d-integral(ds,a,b,2)),
                clear=clear,opposed=clear and d*si<0,gap=abs(d-abs(d)*si))


def bounds(z,out):
    m = z[z.group=='mixed'].copy()
    rows = []
    for span in ['100','200','late','500']:
        a,b = SPANS[span]
        q = pd.DataFrame([response(r,a,b) for r in m.itertuples()],index=m.index)
        x = m.join(q)
        for case,label,t in layers(x):
            t = t.copy()
            cols = ['d','mag','absInt','zero','reset','quad','eps']
            if label.startswith('fallback'):
                t.loc[~t['hist'],cols] = 0
                t.loc[~t['hist'],'zero'] = 1
            for day,y in [('all',t),*t.groupby('day')]:
                u = y[y.clear & y['hist']]
                o = u[u.opposed]
                rows.append(dict(case=case,layer=label,span=span,day=day,**counts(y),
                                 **weights(y).dot(y[cols]).to_dict(),clearN=len(u),opposedN=len(o),
                                 opposedFlights=o.key.nunique(),gapBound=weights(u)@u.gap if len(u) else np.nan,
                                 opposedBound=weights(o)@o.gap if len(o) else np.nan))
        for case,t in x.groupby('case'):
            if span!='late':
                ref = pd.read_csv(C7/'commands.csv')
                w = 'Wt' if case.startswith('Wt') else 'Wbeta'
                rud = int(case[len(w):])
                v = ref.query("group=='mixed' and wind==@w and rud==@rud and pair=='M4' and method=='G' and ms==@b*1000/480")
                assert len(v)==1 and abs(weights(t)@t.mag-v.Qmag.iloc[0])<1e-6
            if span=='500':
                assert (t.loc[t['hist'],'mag']>t.loc[t['hist'],'eps']).any()
    save(rows,'bounds',out)
    return x
