"""Piecewise affine quadrature, both sides evaluated within each open cell."""
from scipy.integrate import trapezoid
from model import np,ip,grid,nodes,trend


def absolute(y):
    a,b = y.T
    den = abs(a)+abs(b)
    return den/2-np.where(a*b<0,abs(a*b)/np.maximum(den,1e-300),0)


def paired(m,t,y,clock,lo=0,hi=.5,exclude=False):
    s,u = clock
    edges = np.unique(np.r_[t,m.knots,s])
    widths = []
    if exclude:
        for seam in m.seams:
            j = t.searchsorted(seam)
            if j>=len(t) or not j:
                continue
            a,b = t[j-1],t[j]
            widths.append((seam-(b-a),seam+(b-a)))
        edges = np.unique(np.r_[edges,np.ravel(widths)])
    z = ip(edges,s,u)
    v = nodes(lo,hi,np.union1d(z,z-1))
    v = v[np.r_[True,np.diff(v)>1e-13]]
    dv = np.diff(v)
    vv = np.c_[v[:-1],v[1:]]
    keep = np.ones(len(dv),bool)
    rows = []
    for i in [0,1]:
        h = ip(vv+i,u,s)
        mid = h.mean(1,keepdims=True)
        for a,b in widths:
            keep &= ~((mid[:,0]>=a)&(mid[:,0]<=b))
        rows.append(dict(t=h,Y=ip(h,t,y),**m.at(h,mid)))
    weight = dv*keep
    coverage = weight.sum()/(hi-lo)
    assert coverage>0
    weight /= weight.sum()
    d = {k:rows[1][k]-a for k,a in rows[0].items()}
    def mean(a):
        return weight@a.mean(1)
    obs,C,L,dt = [mean(d[k]) for k in ('Y','C','L','t')]
    assert abs(L-C-m.b*dt)<1e-10
    if u is m.v:
        assert max(abs(mean(d[k])) for k in ('H','I','C'))<1e-10
        C,L = 0.,m.b*dt
    e,f = d['Y']-d['C'],d['Y']-d['L']
    return dict(obs=obs,C=C,L=L,dt=dt,base=C-obs,new=L-obs,coverage=coverage,
                gain=abs(C-obs)-abs(L-obs),zero=abs(obs)-abs(obs-m.b*dt),
                pointC=weight@absolute(e),pointL=weight@absolute(f))


def split(m,t,y,end=.5):
    s = nodes(0,end,np.union1d(m.knots,t))
    h = np.c_[s[:-1],s[1:]]
    a = m.at(h,h.mean(1,keepdims=True))
    a['Y'] = ip(h,t,y)
    return {k:np.diff(s)@v.mean(1)/end for k,v in a.items()}


def thin(x,p):
    return np.unique(np.r_[0,np.arange(1+p,len(x)-1,2),len(x)-1])


def diagnostics(m,t,y,pub,review):
    _,e,x,a,b,_ = review
    d1,enc = (grid,m.v),(e,x)
    out = {}
    for name,clock in [('D',d1),('E',enc)]:
        def add(label,left=0,right=.5,**kw):
            out[name+label] = paired(m,t,y,clock,left,right,**kw)
        add('')
        add('1',0,.25)
        add('2',.25,.5)
        add('pure',a,b)
        add('noseam',exclude=True)
        if ip(.5,*clock)>=2:
            add('other',.5,1)
            add('full',0,1)
        first = ip(t[t>0][0],*clock)
        if first>0:
            add('start',0,first)
            out[name+'start']['mass'] = 2*first
        if pub[0]<=0 and pub[-1]>=ip(1.5,clock[1],clock[0]):
            out[name+'pub'] = paired(m,pub,y,clock)
        for p in [0,1]:
            i = thin(t,p)
            j = thin(e,p)
            co = d1 if name=='D' else (e[j],x[j]-ip(0,e[j],x[j]))
            if ip(.5,*co)>=1.5:
                out[name+'thin'+str(p)] = paired(m,t[i],y[i],co)
        for hz in (240,480):
            tg = grid[::480//hz]
            yy = ip(tg,t,y)
            vg = ip(tg,*clock)
            vv = nodes(0,.5,np.union1d(vg,vg-1))
            diff = lambda z: trapezoid(ip(vv+1,vg,z)-ip(vv,vg,z),vv)*2
            curve = m.at(tg)
            c,l,r = map(diff,[curve['C'],curve['L'],yy])
            out[name+str(hz)] = dict(base=c-r,new=l-r,gain=abs(c-r)-abs(l-r),obs=r,C=c,L=l)
    return out
