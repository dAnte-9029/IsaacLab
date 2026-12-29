"""C/D. Only called after saving the input and response gates."""
from gate import ar, np, pd, grid, interp, template, deg, EPS
from bounds import SPANS, integral
from study import protection


def truth(r,h):
    y = dict(quat=h['q'])
    for k,fields in [('p','vx vy vz'),('q','q[1] q[2] q[3] q[0]'),('w','xyz[0] xyz[1] xyz[2]')]:
        t,_,v = ar.cache(r,k,fields.split())
        if k=='q':
            v = np.unwrap(ar.R.from_quat(v).as_euler('xyz'),axis=0)
        a = interp(t,v,r.t+grid*1e6)
        if k=='w':
            y['p'],y['q'],y['r'] = a.T
        else:
            y['vel' if k=='p' else 'ang'] = a
    return y


def predictions(r,h):
    g,m,f = [r.b[k] for k in '0M4']
    if h['past'] is None:
        return {k:r.nm['q'] for k in ['H','S','Hc','Sc']}
    dm,ds = m['q']-g['q'],f['q']-m['q']
    x = {'G0':g['q'],'GM':m['q'],'G4':f['q']}
    a,b = [template(*h['past'],u['turn']) for u in [g,m]]
    for tag in ['', 'c']:
        if tag:
            a,b = [h['q0']+v-v[0] for v in [a,b]]
        total = a+dm+ds
        assert np.max(abs(total-(b+(dm-(b-a))+ds)))<1e-12
        assert np.max(abs(total-(a+f['q']-g['q'])))<1e-12
        for k,v in dict(A=a,H=b,M=a+dm,F=total,S=b+ds).items():
            x[k+tag] = v
    return x


def measure(v,y,base,h,j):
    e = v-y['q']
    result = {}
    for label,(a,b) in SPANS.items():
        raw = e[a:b+1]
        inc = raw-e[0]
        Q = integral(e,a,b)
        duration = deg*(b-a)/480
        row = dict(Q=Q,star=Q-duration*e[0],reset=Q-duration*e[a],delta=inc[-1],
                   raw=np.sqrt(np.mean(raw**2)),inc=np.sqrt(np.mean(inc**2)),
                   rawBias=raw.mean(),incBias=inc.mean(),rawMAE=abs(raw).mean(),incMAE=abs(inc).mean())
        result[label] = row
    u = result['500']
    assert abs(u['star']-result['200']['star']-result['late']['star'])<1e-11
    theta = deg*(base['ang'][:,1]-y['ang'][:,1])
    roll,yr = base['ang'][:,0],y['ang'][:,0]
    pitch = theta[-1]-theta[0]+integral((v-base['q'])*np.cos(roll))
    yaw = integral(y['r']*np.sin(yr)-base['r']*np.sin(roll))
    proj = integral(v*(np.cos(roll)-1)-y['q']*(np.cos(yr)-1))
    pure = integral(v*np.cos(roll)-base['r']*np.sin(roll))-deg*np.diff(y['ang'][[0,-1],1])[0]
    u.update(pitch=pitch,noY=pitch-yaw,projection=proj,yawTerm=yaw,pure=pure,
             closure=pitch-u['Q']-proj-yaw,meanDiff=(result['late']['Q']/.3-result['200']['Q']/.2)/deg,
             coarse=integral(e-e[0],step=2),anchor=u['Q']-.5*deg*(v[0]-h['q0']),
             post=integral(e-e[j],j) if j>=0 else np.nan)
    return result


def evaluate(s,z,hist):
    keep = z[z['hist']|(z.group=='mixed')]
    records = {r.Index:truth(r,hist[r.Index]) for r in s.itertuples() if r.Index in set(keep.i)}
    scores,axes,signals = [],[],[]
    for idx,r in zip(keep.index,keep.itertuples()):
        h,y = hist[r.i],records[r.i]
        m = r.b['M']
        q = predictions(r,h)
        j = min([8*r.channels[k]['first'] for k in ['left','right','rudder']
                 if r.channels[k]['active']],default=-1)
        meta = dict(idx=idx,case=r.case,day=r.day,key=r.key,group=r.group,history=r.hist)
        for name,v in q.items():
            base = r.b[name[-1]] if name.startswith('G') else m
            rows = measure(v,y,base,h,j)
            if name.startswith('G'):
                a = protection(base,y,240)
                a.update(pitch=rows['500']['pitch'],raw=rows['500']['raw'],q=rows['500']['delta'])
                axes.append(dict(meta,name=name,**a))
            for span,stats in rows.items():
                scores.append(dict(meta,span=span,name=name,**stats))
        er = EPS*deg*.5*(max(abs(q['H']))+max(abs(y['q']))+abs(q['H'][0])+abs(y['q'][0]))
        signals.append(dict(idx=idx,er=er,shift=deg*.5*abs(h['q0']-y['q'][0])))
    df = pd.DataFrame(scores)
    for k in 'AHMFS':
        a,b = [df[df.name==k+suffix] for suffix in ['','c']]
        assert np.max(abs(a[['star','inc']].values-b[['star','inc']].values))<1e-11
    return df,pd.DataFrame(axes),pd.DataFrame(signals).set_index('idx')
