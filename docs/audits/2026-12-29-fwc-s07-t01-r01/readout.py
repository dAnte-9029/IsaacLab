"""FRD, seconds, radians internally. The constructors never receive future truth."""
from archive import np,grid,interp
from scipy.integrate import trapezoid as trap

deg=180/np.pi

def nodes(a,b,t=grid):
    return np.r_[a,t[(t>a)&(t<b)],b]

def avg(t,x):
    return trap(x,t,axis=0)/(t[-1]-t[0])

def waves(ph):
    return np.column_stack([np.cos(2*np.pi*ph),np.sin(2*np.pi*ph)])

def project(t,ph,y):
    W=waves(ph)
    W-=avg(t,W)
    c=np.linalg.solve(avg(t,W[:,:,None]*W[:,None,:]),avg(t,W*y[:,None]))
    return c,W@c

def detrend(t,y):
    x=t-avg(t,t)
    return y-x*avg(t,x*y)/avg(t,x*x)

def harmonic(t,ph,y):
    return 2*avg(t,(y-avg(t,y))*np.exp(-2j*np.pi*ph))

def template(x,y,p):
    assert np.all(np.diff(x)>0)
    # Map Hall-to-Hall fraction to a single periodic interval, no future alignment.
    return np.interp((p-x[0])%1,(x-x[0])/(x[-1]-x[0]),y)

def generate(g,psi,q0,past):
    end=interp(psi,grid,psi[0]+1)
    j=nodes(0,end)
    p=interp(grid,psi,j)
    def mean(x): return avg(j,interp(grid,x,j))
    def center(x): return x-mean(x)
    out=dict(G=g,hold=np.full_like(g,q0))
    if past is None:
        out.update({k:g for k in 'mu direct cont Z P F M Zd Pd Fd Zc Pc Fc'.split()})
        return out,j
    t,xi,q=past[:3]
    mu=avg(t,q)
    direct=template(xi,q,psi)
    out.update(mu=np.full_like(g,mu),direct=direct,cont=q0+direct-direct[0],M=g+(mu-mean(g)))
    G=interp(grid,g,j)
    for suffix,base,history in [('',G,q),('d',detrend(j,G),detrend(t,q))]:
        W=waves(psi)
        z=g-center(W@project(j,p,base)[0])
        out['Z'+suffix]=z
        out['P'+suffix]=z+center(W@project(t,xi,history)[0])
        out['F'+suffix]=g+center(template(xi,history,psi)-template(p,base,psi))
    for k in 'ZPF':
        out[k+'c']=out[k]-(out[k][0]-g[0])
        assert abs(mean(out[k])-mean(g))<1e-11
    assert np.ptp(out['M']-g)<1e-12 and abs(mean(out['M'])-mu)<1e-11
    return out,j

def score(x,y,out,j):
    # Integrate the same piecewise-linear error on each native subinterval.
    psi=x['turn']
    g=x['q']
    e=g-y['q']
    a,b=x['ang'][:,0],y['ang'][:,0]
    cos=np.cos(a)
    Y=y['r']*np.sin(b)-x['r']*np.sin(a)
    roll=g*(cos-1)-y['q']*(np.cos(b)-1)
    theta=(x['ang'][:,1]-y['ang'][:,1])*deg
    J=j[-1]
    spans={'100':(0,.1),'200':(0,.2),'500':(0,.5),'second':(.1,.2),'late':(.2,.5),
           'J':(0,J),'tail':(J,.5)}
    beats={'J':(j,interp(grid,psi,j))}
    if y['B']:
        u,ph=y['B']
        spans['B']=(u[0],u[-1])
        if u[0]>0: spans['wait']=(0,u[0])
        beats['B']=(u,ph)
    rows=[]
    for label,(l,r) in spans.items():
        t=nodes(l,r)
        T=r-l
        def take(v): return interp(grid,v,t)
        def area(v): return deg*trap(take(v),t)
        pitch=np.diff(take(theta)[[0,-1]])[0]
        q,yr,rr=area(e),area(Y),area(roll)
        for k,u in out.items():
            d=u-g
            err=take(u-y['q'])
            change=area(d)
            if k=='M': assert abs(change-T*deg*d[0])<1e-10
            if k in ('Pc','Zc','Fc'):
                assert abs(change-area(out[k[0]]-g)+T*deg*(out[k[0]][0]-g[0]))<1e-10
            Q=q+change
            E=pitch+area(d*cos)
            dq=err-err[0]
            row=dict(span=label,method=k,start=l,end=r,duration=T,turns=np.ptp(take(psi)),
                     Q=Q,pitch=E,noY=E-yr,rollTerm=rr+area(d*(cos-1)),Y=yr,
                     closure=pitch-q-rr-yr,mean=Q/(T*deg),raw=np.sqrt(np.mean(err**2)),
                     inc=np.sqrt(np.mean(dq**2)),delta=dq[-1],cut=u[0]-y['q0'],
                     jump=take(u)[-1]-take(u)[0],level=avg(t,take(u)),shift=change,
                     directTerm=T*deg*(u[0]-y['q'][0]),carry=T*deg*(err[0]-u[0]+y['q'][0]),
                     new=deg*trap(dq,t),adjusted=Q/(T*deg)-(u[0]-y['q'][0]),
                     afterCut=Q-T*deg*e[0],offset=-T*deg*d[0])
            assert abs(Q-row['directTerm']-row['carry']-row['new'])<1e-10
            if label in beats:
                bt,bp=beats[label]
                ht=np.linspace(l,r,129)
                hp=interp(bt,bp,ht)
                v=interp(grid,u,ht)
                obs=interp(grid,y['q'],ht)
                h=harmonic(ht,hp,v)
                ref=harmonic(ht,hp,obs)
                row.update(H=abs(h-ref),amp=abs(h),zero=abs(ref),phaseSpan=np.ptp(bp),
                           Hd=abs(harmonic(ht,hp,detrend(ht,v))-harmonic(ht,hp,detrend(ht,obs))),
                           zeroD=abs(harmonic(ht,hp,detrend(ht,obs))),mean129=avg(ht,v-obs))
                if k=='G':
                    row.update(decompose(t,interp(bt,bp,t),err,e[0]))
            rows.append(row)
    return rows

def decompose(t,p,err,e0):
    m=avg(t,err)-e0
    h=project(t,p,err-e0-m)[1]
    rho=err-e0-m-h
    z=dict(residual=np.sqrt(avg(t,rho*rho)),m=m)
    for name,end in [('100',.1),('200',.2),('all',t[-1])]:
        if end<=t[0]: continue
        a=nodes(t[0],min(t[-1],end),t)
        def I(v): return deg*trap(interp(t,v,a),a)
        z['m'+name]=deg*np.ptp(a)*m
        z['h'+name]=I(h)
        z['rho'+name]=I(rho)
        assert abs(I(err)-deg*np.ptp(a)*(e0+m)-I(h)-I(rho))<1e-10
    assert abs(z['hall'])+abs(z['rhoall'])<1e-10
    return z
