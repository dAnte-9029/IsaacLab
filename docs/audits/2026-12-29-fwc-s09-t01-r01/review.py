from model import np,pd,ip,read,ar,grid,counts


def review(r,c,v):
    e,k = read(c,'e',True)
    h,p = read(c,'h',True)
    m = h>=r.t
    B = ar.cycle(h[m][:2],p[m][:2],e,k/(4096*r.ratio))
    t = (c['w'][2]-r.t)*1e-6
    assert t[0]<=0 and t[-1]>=.5 and np.diff(t).max()<=30000e-6
    e = (e-r.t)*1e-6
    assert e[0]<=0 and e[-1]>=.5
    x = (k-ip(0,e,k))/(4096*r.ratio)
    j = e.searchsorted(0,'right')-1
    assert np.all((np.diff(k[j:])>0)&(np.diff(k[j:])<=2048))
    assert np.diff(e[j:]).max()<=.030001
    clocks = [(grid,v),(e,x)]
    f = t[(t>0)&(t<=.5)]
    z = ip(.5,e,x)
    a = max(ip(f[0],s,u) for s,u in clocks)
    b = min(.5,*[ip(f[-1],s,u)-1 for s,u in clocks])
    n = min(sum((f>=ip(l+i,u,s))&(f<=ip(hh+i,u,s)))
            for s,u in clocks for i in [0,1] for l,hh in [(a,.25),(.25,b)])
    meta = dict(B=B is not None,edge=any(h==r.t),record=z,E=z>=1.5,
                front=1-4*a,back=4*b-1,n=n,pure=a<=.05 and b>=.45 and n>=3,
                qgap=np.diff(t[t>=0]).max()*1000,egap=np.diff(e[j:]).max()*1000)
    return meta,(t,e,x,a,b,None if B is None else (B[0]-r.t)*1e-6)


def gate(w,cs,g,v):
    results = {r.Index:review(r,cs[r.Index],v[r.Index]) for r in w.itertuples()}
    z = g.join(pd.DataFrame({i:o[0] for i,o in results.items()}).T.infer_objects())
    z['S'] = z.mixed & z.P & z.A & z.J & z.D
    z['R'] = z.S & z.E & z.pure
    return z,{i:o[1] for i,o in results.items()}
