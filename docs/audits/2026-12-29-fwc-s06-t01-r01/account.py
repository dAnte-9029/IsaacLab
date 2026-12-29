"""Node and interval accounts. No simulation imports."""
from collections import defaultdict
from scipy.integrate import simpson,cumulative_trapezoid
from scipy.interpolate import interp1d
from archive import check,ref
from prescribe import *
import pandas as pd

t = np.arange(241)/480
deg = 180/np.pi
out = Path(__file__).parent
tables = defaultdict(list)
dot = lambda x,y:(x*y).sum(-1)
peak = lambda x:np.max(np.abs(x))
def at(x,s):
    return interp1d(t,x,axis=0)(s)

def span(a,b):
    return np.r_[a,t[(t>a+1e-12)&(t<b-1e-12)],b]

def intervals(o):
    names = ['early','mid','late','all','beat']
    return dict(list(zip(names,o['spans']))+[
        ('first',(0,dt)),('join',(0,.02)),('short',(.02,.1)),('post',(.02,.2)),('main',(0,.2))])

def measure(z,o):
    y = evaluate(z,o['wind'])
    y.update(q=-z['omega'][:,1],r=-z['omega'][:,2],ang=z['euler']*sign)
    y['I'] = np.c_[y['J'],y['K']]
    y['state'] = np.c_[y['P'],y['H']]
    y['need'] = y['state']-y['state'][0]-y['I']
    y['gravity'] = t[:,None]*np.r_[m*np.array(meta['gravity']),np.zeros(3)]
    y['tailI'] = impulse(y['tail'])
    y['midArm'] = impulse(cross(np.diff(y['arm'],axis=0)/2,y['net'][:,:3]))
    y['qfk'] = dot(y['L'],y['Z'])
    close(y['qfk'],y['q'],atol=1e-9)
    if 'support' in z:
        f,k = [mv(y['A'][:-1],x) for x in np.split(z['support'],2,1)]
        y['actual'] = impulse(np.c_[f,k+cross(y['arm'][:-1],f)])
        y['fixed'] -= impulse(cross((y['x']+y['C']-y['x'][0])[:-1],f))+y['actual'][:,3:]
        R = rot(z['bframe'].reshape(-1,4)).reshape(241,6,3,3)
        rel,u = fk(y['A'],y['v'],z['omega'],z['joint'],z['joint_velocity'])[-2:]
        X = z['bpos']-z['position'][:,None]
        raw = book(X,z['bvel']+o['wind']*sign,z['bomega'],R,rel,u,y['A'])
        y['qraw'] = dot(raw['L'],raw['Z'])-y['q']
        close(raw['P'],y['P'],atol=3e-5,rtol=0)
        close(raw['C'],y['C'],atol=3e-5,rtol=0)
        y['Hraw'] = raw['H']-y['H']
        parts = []
        for i,j in enumerate(meta['ids']):
            f,k = [mv(R[:-1,j],q) for q in np.split(z['link'][:,i],2,1)]
            parts.append(np.c_[f,k+cross(X[:-1,j]-raw['C'][:-1],f)])
        y['loadErr'] = impulse(sum(parts)-y['net'])
        y['left'],y['right'] = map(impulse,parts[1:])
    else:
        y['actual'] = np.zeros_like(y['need'])
    y['eps'] = y['need']-y['actual']
    y['qext'] = dot(y['L'],y['eps'][:,3:])
    return y

def split(f,r,key):
    A,B = f['A'][:-1],r['A'][:-1]
    def body(y):
        U = tr(y['A'][:-1])
        return mv(U,y['arm'][:-1]),mv(U,y[key][:,:3]),mv(U,y[key][:,3:])
    a,x,p = body(f)
    b,y,q = body(r)
    avg = (A+B)/2
    arm = cross(a-b,(x+y)/2)
    return dict(proj=impulse(np.c_[mv(A-B,(x+y)/2),mv(A-B,(p+q)/2)]),
                body=impulse(np.c_[mv(avg,x-y),mv(avg,p-q-arm)]),
                arm=impulse(np.c_[x*0,mv(avg,arm)]))

def pair(f,r,D):
    L = (f['L']+r['L'])/2
    Z = (f['Z']+r['Z'])/2
    h = r['h']-f['h']
    W = dict(initial=np.broadcast_to(f['state'][0]-r['state'][0],f['state'].shape),
             minus=-r['need'],feedback=f['I']-r['I'],eps=f['eps'])
    W.update(split(f,r,'net'))
    W.update({'tail'+k:v for k,v in split(f,r,'tail').items()})
    W['tail'] = f['tailI']-r['tailI']
    W['net'] = W['minus']+W['feedback']
    close(W['feedback'],W['proj']+W['body']+W['arm'],atol=1e-10)
    close(W['tail'],W['tailproj']+W['tailbody']+W['tailarm'],atol=1e-10)
    Q = {k:dot(L,v[:,3:]) for k,v in W.items()}
    Q.update(relative=dot(L,h),
             config=dot(mv((f['A']+r['A'])/2,f['b']-r['b']),Z),
             attitude=dot(mv(f['A']-r['A'],(f['b']+r['b'])/2),Z),
             RD=r['q']-D['q'],dq=f['q']-D['q'])
    # Alternative world-axis factorization is a check only.
    axes = [-y["A"][:,:,1] for y in (f,r)]
    inv = [y["inv"] for y in (f,r)]
    close(mv((inv[0]+inv[1])/2,axes[0]-axes[1])+mv(inv[0]-inv[1],(axes[0]+axes[1])/2),
          f["L"]-r["L"],atol=1e-10)
    Q['algebra'] = Q['dq']-sum(Q[k] for k in 'initial minus feedback eps relative config attitude RD'.split())
    close(Q['algebra'],0,atol=1e-9)
    Q.update(internal=Q['relative']+Q['config'],
             supportCheck=dot(L,-r['actual'][:,3:]),
             armErrorF=dot(L,f['midArm']),armErrorR=dot(L,r['midArm']),
             closureF=dot(L,f['eps'][:,3:]),closureR=dot(L,r['eps'][:,3:]))
    V = {k:v[:,:3]/m for k,v in W.items()}
    V.update(offset=f['v']-r['v']-(f['P']-r['P'])/m,RD=r['v']-D['v'],dv=f['v']-D['v'])
    close(V['dv'],sum(V[k] for k in 'initial minus feedback eps offset RD'.split()),atol=1e-10)
    return W,Q,V,L

def integrals(Q,s):
    y = at(np.stack(list(Q.values()),1),s)
    return [dict(zip(Q,x*deg)) for x in [np.trapz(y,s,axis=0),simpson(y,x=s,axis=0),y[0]*(s[-1]-s[0])]]

def angles(f,D,s):
    def obs(y):
        roll,pitch,_ = at(y['ang'],s).T
        q,r = at(y['q'],s),at(y['r'],s)
        ints = deg*np.trapz(np.c_[q,q*(np.cos(roll)-1),-r*np.sin(roll)],s,axis=0)
        theta = deg*(pitch[-1]-pitch[0])
        return np.r_[ints,theta-ints.sum(),theta]
    F,G = obs(f),obs(D)
    v = F-G
    return dict(zip(['Q','roll','yaw','defect','theta'],v),defF=F[3],defD=G[3],
                thetaF=F[4],thetaD=G[4],QF=F[0],QD=G[0])

def harmonic(o,Q,a,b):
    s = np.linspace(a,b,129)
    ph = np.interp(s,o['et'],o['count'])
    x = at(np.stack(list(Q.values()),1),s)
    mean = np.trapz(x,s,axis=0)/(b-a)
    z = 2*np.trapz((x-mean)*np.exp(-2j*np.pi*(ph-ph[0]))[:,None],s,axis=0)/(b-a)
    return {k:(mu,c) for k,mu,c in zip(Q,mean,z)}

def reference(n,o):
    def values(k):
        file = check(ref/f'{n-1}Afree.npz')
        with np.load(file) as z:
            init = z[k][z['t']>=0][:1]
        return np.concatenate([init]+[np.load(check(f))[k] for f in sorted((ref/f'{n-1}A').glob('seg*.npz'))])
    M = np.diag([-1,1,-1])
    ts = values('t')
    rotU = M@values('R')@M
    return dict(t=ts,A=rotU,w=values('rate'),v=values('vel')[:,0]@M)

def clocks(key,o,u,F,R):
    A0 = rot(F['quat'])[0]
    x,B = path(A0,R['goal'][:,:3]+o['wind']*sign,R['goal'][:,3:])
    for name,z in [('F',F),('R',R),('target',None),('UV',None)]:
        if z is not None:
            A = sign[:,None]*rot(z['quat'])*sign
            v = z['link_velocity']*sign+o['wind']
            w = z['omega']*sign
            pos = (z['position']-z['position'][0])*sign+t[:,None]*o['wind']
            ts = t
        elif name=='target':
            A = sign[:,None]*B*sign
            pos,v,w,ts = x*sign,R['goal'][:,:3]*sign+o['wind'],R['goal'][:,3:]*sign,t
        else:
            A,v,w,ts = (u[k] for k in ('A','v','w','t'))
            pos = cumulative_trapezoid(v,ts,axis=0,initial=0)
        def get(y,s):
            return interp1d(ts,y,axis=0,fill_value='extrapolate')(s)
        def distance(A,ang):
            return deg*Rotation.from_matrix(tr(Rotation.from_euler('xyz',ang).as_matrix())@A).magnitude()
        for label,s in [('cut',[0]),('step',[dt]),('join',[.02]),('early',[.1]),('main',[.2]),('all',[.5]),
                        ('nodes',t),('after',t[t>=.02]),('async',None)]:
            if s is None:
                def diff(k,y,sl):
                    c = o[k+'time']
                    ok = (c>=0)&(c<=.5)
                    return get(y,c[ok])-o[k+'src'][ok,sl]
                c = o['qtime']
                ok = (c>=0)&(c<=.5)
                da = distance(get(A,c[ok]),o['qsrc'][ok])
                dv,dw,dx = diff('p',v,slice(3)),diff('w',w,slice(3)),diff('p',pos,slice(3,6))+o['pos'][0]
                pitch = np.nan
            else:
                da = distance(get(A,s),at(o['ang'],s))
                dv,dw,dx = get(v,s)-at(o['v'],s),get(w,s)-at(o['w'],s),get(pos,s)-at(o['pos'],s)+o['pos'][0]
                pitch = deg*(Rotation.from_matrix(get(A,s)).as_euler('xyz')[:,1]-at(o['ang'],s)[:,1])
            if s is None or len(s)>1:
                pitch = np.nan
                vals = np.concatenate([abs(vv).max(0) for vv in [dv,dw,dx]])
            else:
                vals = np.c_[dv,dw,dx][0]
                pitch = pitch[0]
            tables['clock'].append(dict(**key,model=name,when=label,att=peak(da),pitch=pitch,
                                         **dict(zip('vn ve vd p q r north east down'.split(),vals))))

def sensitivity(key,n,o,f,R,r,s):
    """Pure readout clock change. Feed no data back to the solver."""
    a,b = s[[0,-1]]
    # Use original source and publication observations from the audited R03
    # comparison on supported spans, without exporting either time series.
    motion = pd.read_csv(check(ref/'motion.csv'))
    name = key['span']
    ids = dict(early=[0],mid=[1],late=[2],all=[3],beat=[4],main=[0,1])
    if name not in ids:
        return
    g = motion[(motion.day==n)&motion.h.isin(ids[name])]
    cols = ['Q','pitch','parallel','climb','R']
    vals = g.groupby('model')[cols].sum()
    change = vals.loc['obs']-vals.loc['pub']
    X,B = path(f['A'][0],R['goal'][:,:3]+o['wind']*sign,R['goal'][:,3:])
    pose = deg*Rotation.from_matrix(tr(r['A'])@B).magnitude()
    dx = r['x']-r['x'][0]-X
    tables['sensitivity'].append(dict(**key,**dict(zip(['Q','theta','dvX','dvU','yaw'],change)),
                                      toTargetDeg=peak(at(pose,s)),toTargetM=peak(at(dx,s))))
