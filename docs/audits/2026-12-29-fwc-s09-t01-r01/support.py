"""Support only. No angular velocity values."""
from register import ROOT, ar, np, pd, register


def clocks(r):
    out = {}
    lo, hi = r.start, r.support
    for k in 'pqwehfms':
        path = ROOT/str(r.key)/(k+'.parquet')
        ts, sample = 'timestamp_us', 'timestamp_sample_us'
        pub = 'availability_us' if k in 'ef' else ts
        cols = list(dict.fromkeys([ts, pub]+([sample] if k in 'pqwef' else [])))
        z = pd.read_parquet(path, columns=cols)
        src = sample if sample in z and z[sample].min()>0 else ts
        t, p = z[src].values, z[pub].values
        assert (np.diff(t)>0).all() and (np.diff(p)>=0).all()
        i = t.searchsorted(r.start)
        if k in 'fms':
            i = t.searchsorted(r.t-500000,'right')-1
        j = t.searchsorted(r.stop,'right') if k=='h' else t.searchsorted(r.stop)+1
        if k in 'ms':
            ticks = r.t+np.arange(-30,30)*1e6/60
            idx = p.searchsorted(ticks,'right')-1
            assert idx.min()>=i and max(ticks-p[idx])<=160000
            j = idx[-1]+1
        assert 0<=i<j<=len(t)
        lo, hi = min(lo,t[i]), max(hi,t[j-1])
        n = min(p.searchsorted(r.t,'right'),t.searchsorted(r.t,'right'),j)-i
        out[k] = path, src, t[i:j], n
    if r.day=='2026-09-13' and r.flight==4:
        assert hi<98734722 or lo>104517960
    return out


def read(c,k,future=False):
    field = dict(e='total_count',h='pulse_count',f='frequency_hz')[k]
    path,src,t,n = c[k]
    if not future:
        t = t[:n]
    z = pd.read_parquet(path, columns=[src,field],
                        filters=[(src,'>=',int(t[0])),(src,'<=',int(t[-1]))])
    assert np.array_equal(z[src],t)
    return t,z[field].to_numpy(float)


def past(c,k):
    _,_,t,n = c[k]
    assert n>0
    return t[:n]


def counts(x,a,b):
    y = x[(x>=a)&(x<=b)]
    m = (a+b)/2
    return len(y), min(sum(y<m),sum(y>=m))


def overlap(w,e,x):
    l,r = max(e[0],w[0]),min(e[-1],w[-1])
    a,z = np.interp([l,r],e,x)
    span = np.clip(z-a-1,0,1)
    pairs = [counts(np.interp(t[(t>=l)&(t<=r)],e,x),z-span-i,z-i)
             for t in (w,e) for i in (0,1)]
    return dict(span=span,age=-r/1000,wn=min(p[0] for p in pairs[:2]),
                en=min(p[0] for p in pairs[2:]),half=min(p[1] for p in pairs))


def pred(r,c,loc):
    w = past(c,'w')-r.t
    att = (r.t-past(c,'q')[-1])/1000
    assert 0<=att<=30
    h,p = read(c,'h')
    e,k = read(c,'e')
    f = read(c,'f')[1][-1]
    x = k/(4096*r.ratio)
    phi = (x[-1]-ar.interp(e,x,h[h<=e[-1]][-1])+f*(r.t-e[-1])*1e-6)%1
    assert abs(phi-r.phi)<1e-7
    P = ar.cycle(h[-2:],p[-2:],e,x)
    ok = P is not None and w[0]<=h[-2]-r.t and w[-1]>=h[-1]-r.t
    e = e-r.t
    w,e0 = w[w>=-500000],e[e>=-500000]
    k0 = k[e>=-500000]
    assert np.all((np.diff(k)>0)&(np.diff(k)<=2048))
    wg,eg = np.diff(w).max(),np.diff(e0).max()
    assert max(wg,eg)<=30000
    o = overlap(w,e0,k0/(4096*r.ratio))
    A = o['span']>=.5 and min(o['wn'],o['en'])>=6 and o['half']>=2
    turns = []
    for wind in ('Wt','Wbeta'):
        for rud in (10,-10):
            path,j = loc[r.Index,wind,rud]
            path = path.with_name(path.name.replace('meta.npz','M.npz'))
            phase = np.unwrap(ar.slot(path,'phase',j,1))/(2*np.pi)
            assert len(phase)==241 and np.all(np.diff(phase)>0)
            assert abs((phase[0]-phi+.5)%1-.5)<1e-5
            turns.append(phase-phase[0])
    assert all(np.array_equal(turns[0],a) for a in turns)
    v = turns[0]
    return dict(day=r.day[-2:],key=r.key,mixed=r.group=='mixed',att=att,P=ok,A=A,
                wg=wg/1000,eg=eg/1000,J=v[-1]>=1,D=v[-1]>=1.5,turn=v[-1],
                pulse=len(h),right=e[-1]<h[-1]-r.t,**o),v


def prepare():
    w,loc = register()
    cs = {r.Index:clocks(r) for r in w.itertuples()}
    rows = {r.Index:pred(r,cs[r.Index],loc) for r in w.itertuples()}
    return w,cs,pd.DataFrame({i:r[0] for i,r in rows.items()}).T.infer_objects(),{i:r[1] for i,r in rows.items()},loc
