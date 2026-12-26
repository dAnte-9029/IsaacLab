"""Lock measurement brackets and causal features before fitting."""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
from concurrent.futures import ProcessPoolExecutor
from t02_data import TMP, lock, read, save, s, pairs


def clock(d):
    t = d.timestamp_sample_us.to_numpy()
    return t if t.min()>0 else d.timestamp_us.to_numpy()


def valid(t,a,b,limit,bad=None):
    assert (np.diff(t)>0).all()
    l = t.searchsorted(a,'right')-1
    r = t.searchsorted(b)
    gap = np.diff(t)>limit
    if bad is not None:
        gap |= bad
    return (l>=0)&(r<len(t))&s.clean(gap,l.clip(0),r.clip(max=len(t)-1)-1)


def interp(t,v,x):
    assert x.min()>=t[0] and x.max()<=t[-1]
    return np.interp(x,t,v)


def held(t,v,x):
    j = t.searchsorted(x,'right')-1
    assert not j.size or j.min()>=0
    return v[j]


def windows(m):
    p = pd.read_parquet(TMP/'pairs.parquet').query('keepFalse')
    rows = []
    for j,r in p.iterrows():
        for side,k,t in [(1,r.a,r.t),(-1,r.b,r.u)]:
            rec = m[m.key==k].iloc[0].copy()
            rec.update(dict(t=t,score=t,stop=t+r.ms*1000,family='pair'+str(r.ms),status='ok'))
            rec['pair'],rec['sideID'] = j,side
            rows.append(rec)
    good = m.query("status=='ok' and family not in ['3000','4000','5000']").copy()
    more = []
    for h,pattern,sub in [('500','diff',[100,200]),('1000','motor',[200,500])]:
        fixed = good[(good.family==h)&(good.labels.str.contains(pattern+'[+-]')|good.labels.eq('small'))]
        for n in sub:
            more.append(fixed.assign(family=h+'at'+str(n),stop=fixed.t+n*1000))
    return pd.concat([good,*more,pd.DataFrame(rows)],ignore_index=True)


def blocks(t,u,edges):
    # Exact primitive of the publication-time step function.
    area = np.vstack([np.zeros(4),np.cumsum(np.diff(t)[:,None]*u[:-1],0)])
    i = t.searchsorted(edges,'right')-1
    assert i.min()>=0
    vals = area[i]+(edges-t[i])[...,None]*u[i]
    return np.diff(vals,axis=1)/np.diff(edges)[...,None]-u[i[:,0],None,:]


def prepare(g):
    k = g.key.iloc[0]
    d = read(k,'state e f h m s w q p tas ref')
    st,e,f,h = [d[x] for x in ('state','e','f','h')]
    g = g.copy().reset_index(drop=True)
    t,a,b = [g[x].values.astype('i8') for x in ['t','score','stop']]
    pub = st.state_publication_us.values
    o = pub.searchsorted(t)
    assert (pub[o]==t).all()
    end = pub.searchsorted(b)
    g['drive'] = s.clean(~st.valid_frequency|~st.valid_encoder,o,end)
    nt,raw,age = s.tape(d['m'],d['s'])
    u = pairs.coords(raw)
    grid = t[:,None]+np.arange(-500000,1,20000)
    ctx = s.context(d,t)
    g['context'] = np.isfinite(ctx).all((1,2))
    g['tas'] = ctx[:,-1,0]
    g['f'] = st.flap_frequency_hz.values[o]
    g['M'] = held(nt,u,t)[:,0]
    scale = 4096*g.ratio.iloc[0]
    count = e.total_count.to_numpy(float)
    et,ft = clock(e),clock(f)
    fv = f.frequency_hz.values
    for name,frame,times,values in [('enc',e,et,count/scale),('freq',f,ft,fv)]:
        av = frame.availability_us.to_numpy()
        bad = (np.diff(count)<0)|(np.diff(count)>2048) if name=='enc' else (fv[:-1]<=0)|(fv[1:]<=0)
        bad |= ~np.isfinite(np.diff(values))
        g[name+'Bracket'] = (times[0]<=t)&(times[-1]>=b)
        g[name+'GapOK'] = valid(times,t,b,30000)
        g[name+'OK'] = valid(times,t,b,30000,bad)
        g[name+'Pub'] = valid(av,t,b,30000,bad)
    g['eligible'] = g.drive & g.encOK & g.freqOK
    g['available'] = g.eligible & g.encPub & g.freqPub
    g['phase0'] = np.nan
    if len(h):
        ht = clock(h)
        j = ht.searchsorted(t,'right')-1
        ea = e.availability_us.to_numpy()
        last = ea.searchsorted(t,'right')-1
        ok = (j>=0)&(t-ht[j]<450000)&(ht[j]>=et[0])&(et[last]>=ht[j])&valid(et,ht[j],et[last],30000,np.diff(count)<0)
        if ok.any():
            g.loc[ok,'phase0'] = ((count[last[ok]]-interp(et,count,ht[j[ok]]))/scale+(t[ok]-et[last[ok]])*1e-6*g.f.values[ok])%1
    # Derivative normal equations per flight on valid 1 s training supports.
    use = (g.family=='1000') & g.eligible
    i = t[use].searchsorted(ft[:-1],'right')-1
    sel = (i>=0)&(ft[1:]<=b[use][i])&(fv[:-1]>1)&(fv[1:]>1)&(ft[:-1]>=nt[0]) if use.any() else np.zeros(len(i),bool)
    X = np.c_[np.ones(sel.sum()),held(nt,u,ft[:-1][sel])[:,0],fv[:-1][sel]]
    y = np.diff(fv)[sel]*1e6/np.diff(ft)[sel]
    eq = X.T@np.c_[X,y]/max(len(X),1)
    # C1 governor prehistory and input sampled only at control ticks before stop.
    ticks = t[:,None]+np.arange(-30,120)*1e6/60
    motor = held(nt,u,np.minimum(ticks,b[:,None]-1))[:,:,0]
    g['seed'] = held(pub,st.flap_frequency_hz.values,t-500000)
    g['f0'] = held(f.availability_us.values,fv,t)
    fit = np.full((len(g),60),np.nan)
    if use.any(): fit[use] = interp(ft,fv,t[use,None]+np.arange(1,61)*1e6/60)
    # History inputs from published E5 states, in FRD / NED.
    x = held(pub,st[s.STATE].values,grid)
    rot = R.from_quat(x[:,:,[4,5,6,3]].reshape(-1,4))
    angles = rot.as_euler('xyz').reshape(len(g),26,3)
    body = rot.inv().apply(x[:,:,:3].reshape(-1,3)).reshape(len(g),26,3)
    hist = np.concatenate([x[:,:,:3],body,angles[:,:,:2],x[:,:,7:],ctx],axis=2)
    past = np.c_[hist[:,-1],hist.mean(1),hist[:,-1]-hist[:,0],hist[:,13:].mean(1)-hist[:,:13].mean(1)]
    future = blocks(nt,u,t[:,None]+(b-t)[:,None]*np.linspace(0,1,5)).reshape(len(g),-1)
    for name,z in zip(['preClimb','preFront','preP','preQ'],[-2,3,8,9]):
        col = 2 if z==-2 else z
        g[name] = (hist[:,-1,col]-hist[:,0,col])*np.sign(z)
    g['refP'] = ctx[:,-1,1]
    g['p0'] = x[:,-1,7]
    g['roll0'] = np.degrees(angles[:,-1,0])
    for v,hz in s.POINTS:
        g[str(v)] = ((g.tas-v).abs()<=.25)&((g.f-hz).abs()<=.1)
    return g, motor, fit, past, future, eq


if __name__=='__main__':
    m,dev = lock()
    with ProcessPoolExecutor(6) as pool:
        parts = list(pool.map(prepare,[g for _,g in windows(m).groupby('key')]))
    tab,*arr = zip(*parts)
    df = pd.concat(tab,ignore_index=True)
    df.to_parquet(TMP/'locked.parquet')
    np.savez(TMP/'design.npz',**{name:np.concatenate(v) for name,v in zip(['motor','fit','past','future'],arr)},eq=np.stack(arr[-1]))
    fields = 'drive encBracket encGapOK encOK freqBracket freqGapOK freqOK eligible available context'.split()
    save(df.groupby('family')[fields].sum().assign(statusOK=df.groupby('family').size()).reset_index(),'coverage')
    print(df.groupby('family')[['eligible','available']].sum(),(df.f-df.f0).abs().describe(),np.isfinite(arr[-1]).all())
