from support import ar, np, pd, past, read, counts
from readout import avg, trap, nodes, template, grid

ip = np.interp


def trend(w,q,e,x,span):
    z = ip(min(w[-1],e[-1]),e,x)
    a = z-span
    phase = np.union1d(x,ip(w,e,x))
    v = np.unique(np.r_[nodes(a,z,np.union1d(phase,phase+1)),(a+z)/2])
    s,u = ip(v,x,e),ip(v-1,x,e)
    assert u.min()>=w[0]-1e-12 and s.max()<=w[-1]+1e-12
    d = ip(s,w,q)-ip(u,w,q)
    dt = s-u
    b = trap(d,s)/trap(dt,s)
    # Exact integral of the quadratic product via Simpson per interval.
    m = (s+u)/2
    prod = dt*m
    tb = np.diff(s)@(prod[:-1]+prod[1:]+(dt[1:]+dt[:-1])*(m[1:]+m[:-1]))/6/trap(dt,s)
    halves = [trap(d[j],s[j])/trap(dt[j],s[j]) for j in [v<=(a+z)/2,v>=(a+z)/2]]
    return b,tb,*halves


def lock(r,c,v,span,loc):
    cut = r.t
    h,p = read(c,'h')
    e,k = read(c,'e')
    path,src,_,_ = c['w']
    w = past(c,'w')
    # Original C7 P brackets only. No earlier node enters A.
    w = w[w>=min(cut-500000,w[w<=h[-2]][-1])]
    data = pd.read_parquet(path,columns=[src,'timestamp_us','xyz[1]'] if src!='timestamp_us'
                           else [src,'xyz[1]'],filters=[(src,'>=',int(w[0])),(src,'<=',int(w[-1]))])
    assert np.array_equal(data[src],w) and max(data.timestamp_us)<=cut
    q = data['xyz[1]'].to_numpy(float)
    assert np.isfinite(q).all() and np.diff(w).max()<=30000
    x = k/(4096*r.ratio)
    u,xi = ar.cycle(h[-2:],p[-2:],e,x)
    y = ip(u,w,q)
    u = (u-cut)*1e-6
    j,l = w>=cut-500000,e>=cut-500000
    args = ((w[j]-cut)*1e-6,q[j],(e[l]-cut)*1e-6,x[l])
    b,tb,b1,b2 = trend(*args,span)
    path,i = loc[r.Index,'Wt',10]
    psi = np.unwrap(ar.slot(path.with_name(path.name.replace('meta.npz','M.npz')),'phase',i,1))/(2*np.pi)
    assert np.array_equal(psi-psi[0],v)
    return Model(psi,u,xi,y,q[-1],b,tb,b1,b2,args)


class Model:
    def __init__(self,psi,u,x,y,q0,b,tb,b1,b2,args):
        self.psi,self.u,self.x,self.y,self.q0 = psi,u,x,y,q0
        self.b,self.tb,self.b1,self.b2,self.args = b,tb,b1,b2,args
        self.mu,self.mid = avg(u,y),u[[0,-1]].mean()
        self.v = psi-psi[0]
        self.J = ip(1,self.v,grid)
        self.x0 = template(x,y,psi[0])
        self.c0 = self.x0-b*template(x,u,psi[0])
        self.seams = ip(np.arange(np.floor(psi[0])+1,psi[-1]+1e-13),psi,grid)
        a = np.arange(np.floor(psi[0]),np.floor(psi[-1])+1)
        phase = (a[:,None]+x/x[-1]).ravel()
        self.knots = np.union1d(grid,ip(phase,psi,grid))

    def at(self,t,ref=None):
        p = ip(t,grid,self.psi)
        f = p-np.floor(p if ref is None else ip(ref,grid,self.psi))
        H,U = ip(f,self.x/self.x[-1],self.y),ip(f,self.x/self.x[-1],self.u)
        b = self.b
        C = H-b*U
        return dict(H=H,I=H-b*self.mid,C=C,L=C+b*t,Hc=H+self.q0-self.x0,
                    Cc=C+self.q0-self.c0,Lc=C+b*t+self.q0-self.c0,U=U)
