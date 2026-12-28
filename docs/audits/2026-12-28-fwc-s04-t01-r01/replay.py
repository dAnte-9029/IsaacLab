"""Offline only. Seconds, SI, radians internally. Request exports f,s,d,r in Hz,deg."""
from functools import lru_cache
import numpy as np
from c1b3 import PHASE_ROLL, allocate
from mirror import mirror
from qualify import D, CACHE, JOBS, OUT, c, initial, Pool, pd

TURN = 4096*7.909090996


def clock(end, hz, delay=0., half=False):
    k = 2*np.arange(end*hz)+int(half)
    tau = k/(2*hz)
    return k*480//(2*hz), tau, tau+delay


def recent(times, query):
    return np.searchsorted(times,query+1e-12,side='right')-1


def integral(t,x,a,b,linear=False):
    """Exact primitive of PL or right-continuous ZOH data at fractional limits."""
    dx = np.diff(x,axis=0) if linear else np.zeros_like(x[:-1])
    dt = np.diff(t)[:,None]
    area = np.vstack([np.zeros(x.shape[1]),np.cumsum((x[:-1]+dx/2)*dt,axis=0)])
    slope = np.vstack([dx/dt,np.zeros(x.shape[1])])
    def at(u):
        j = recent(t,u).clip(0)
        h = (u-t[j])[:,None]
        return area[j]+h*(x[j]+h*slope[j]/2)
    return (at(b)-at(a))/(b-a)[:,None]


def encoder(src,pub,count,q,reset=None):
    """Unwrapped relative counts. Discontinuities split the source stream per slot."""
    reset = np.zeros(len(src),bool) if reset is None else reset.copy()
    reset[0] = True
    reset[1:] |= ((np.diff(src)<=0)|(np.diff(src)>.0121)|(np.diff(pub)<=0)|
                  (np.diff(count)<=0)|(np.diff(count)>=2048)|~np.isfinite(np.diff(count)))
    left = np.full(len(src),np.nan)
    starts = np.flatnonzero(reset)
    for i,j in zip(starts,np.r_[starts[1:],len(src)]):
        if j-i>1 and np.isfinite(count[i]):
            rel = count[i:j]-count[i]
            left[i:j] = np.interp(rel-TURN,rel,src[i:j],left=np.nan)
    idx = recent(np.maximum.accumulate(pub),q)
    return np.where(idx>=0,left[idx],np.nan),np.where(idx>=0,src[idx],np.nan)


def dispatch(end,half=False):
    k = 2*np.arange(50*end)+int(half)
    return k/100,k*60//100,(k*480+99)//100,(k*60+99)//100*8


def solve(o,valid,v,h,trim):
    phi,rate,line,tas,z,w = o.T
    bank = line.clip(*np.radians([-6.5,6.5]))
    dd = -1.6*(phi-PHASE_ROLL[v]-bank)-.2*rate
    df = -.4*(tas-v)+.35*w-.04*(z-h)
    ds = .56*(tas-v)+1.08*w+.55*(z-h)
    raw = np.c_[df,-ds,-np.degrees(dd),np.degrees(line),np.degrees(bank)]
    raw[~valid] = 0
    old = np.tile(mirror(trim),(len(o),1))
    g = mirror(allocate(old,raw[:,0],-raw[:,1],np.radians(-raw[:,2]))).astype('f')
    return raw,units(g)


def units(g):
    return np.c_[g[...,0],np.degrees(g[...,1:].astype(float))]


def scenario(job):
    v,m = job
    key = f'{v}-{m}'
    data = c.read(OUT/key)
    means = np.load(CACHE/(key+'.npy'))
    for i,case in enumerate(c.CASES[m]):
        slot(v,m,i,f'{v}-{case}',{k:x[:,i] for k,x in data.items()},means[:,i])


def slot(v,m,i,name,z,means):
    trim = c.command(initial(v,m)).astype('f')[i]
    n = len(means)
    end = n//60
    t = np.arange(8*n+1)/480
    q = t[:-1:8]
    phase = np.unwrap(z['phase'].astype(float))/(2*np.pi)
    assert (np.diff(phase)>0).all()
    true = np.interp(phase[::8][:-1]-1,phase,t,left=np.nan)
    h = np.array([c.reference(v,m,j)[2] for j in range(n)])
    angle = c.reference(v,m,300)[0][i]
    vel,pos,att,gyro = (z[k].astype(float) for k in ('velocity','position','euler','omega'))
    tas = np.linalg.norm(vel,axis=1)
    np.testing.assert_array_equal(z['body_velocity'],z['air'])
    air = np.linalg.norm(z['air'].astype(float),axis=1)
    out = dict(q=q,edges=c.sections(z['phase'])/480,trim=units(trim[None])[0],
               h=h,phase=phase,airError=air-tas)
    clocks = []
    @lru_cache(None)
    def stream(label,hz,delay=0.,half=False):
        step,tau,pub = clock(end,hz,delay,half)
        j = recent(pub,q)
        age = np.where(j>=0,q-step[j]/480,np.nan)
        new = np.diff(j,prepend=-1)
        repeated = np.where(new==0,1/60,0)
        code = label+str(hz)+('h' if half else '')+('D' if delay else '')
        out[code+'_msg'] = np.c_[step,tau,pub]
        out[code+'_age'] = np.c_[age,new,repeated]
        clocks.append(dict(case=name,source=code,quantMax=max(tau-step/480),
                           delay=delay,ageMean=np.nanmean(age),ageMax=np.nanmax(age),
                           new=new.sum(),repeatSeconds=repeated[j>=0].sum(),missing=sum(j<0)))
        return step,pub

    @lru_cache(None)
    def window(p):
        if not p:
            return true,q
        step,pub = stream('E',100,.01,p=='Ph')
        count = phase[step]*TURN
        if p!='Pu':
            count = np.rint(count).astype(np.int64)
        left,right = encoder(step/480,pub,count,q)
        if p=='P':
            shifted,_ = encoder(step/480,pub,count+7031,q)
            np.testing.assert_array_equal(left,shifted)
            hall = pub[np.flatnonzero(phase[step]>=1)[0]]
            out['hall'] = np.array([hall,q[np.flatnonzero((q>=hall)&np.isfinite(left))[0]]])
        return (left,right) if p=='Pl' else (q-(right-left),q)

    @lru_cache(None)
    def state(s):
        if s:
            half = s=='Sh'
            st,tt = stream('X',50,.000492 if s!='Si' else 0.,half)
            a,ta = stream('A',50,.000511 if s!='Si' else 0.,half)
            g,tg = stream('W',100,.000081 if s!='Si' else 0.,half)
            times = np.union1d(ta,tg)
            times = times[times>=max(ta[0],tg[0])]
            e = att[a[recent(ta,times)]]
            w = gyro[g[recent(tg,times)]]
        else:
            times = tt = t
            st = np.arange(len(t))
            e,w = att,gyro
        roll,pitch = e[:,:2].T
        p,y,r = w.T
        rate = p+(y*np.sin(roll)+r*np.cos(roll))*np.tan(pitch)
        course = np.arctan2(vel[st,1],vel[st,0])
        straight = .65*course+.16*pos[st,1]/v
        turn = .65*c.wrap(course-angle)+.16*c.cross(*pos[st,:2].T,angle,v)/v
        return times,np.c_[roll,rate],tt,np.c_[straight,turn,tas[st],pos[st,2],vel[st,2]]

    def branch(label,s='',p='',speed=''):
        l,b = window(p)
        ta,e,tx,x = state(s)
        valid = np.isfinite(l)&(l>=max(ta[0],tx[0]))&(l>=q-199/480)
        if speed:
            st,ts = stream('V',50 if speed=='V50' else 10,0.,speed=='Vh')
            valid &= l>=ts[0]
        a = np.where(valid,l,0)
        stop = np.where(valid,b,.001)
        roll = integral(ta,e,a,stop,not s)
        line,turn,V,H,W = integral(tx,x,a,stop,not s).T
        if speed:
            scalar = air if speed=='air' else tas
            if speed=='truth':
                V = integral(t,tas[:,None],a,stop,True)[:,0]
            else:
                V = integral(ts,scalar[st,None],a,stop)[:,0]
        o = np.c_[roll,np.where((q>=5)&(angle!=0),turn,line),V,H,W]
        o[~valid] = 0
        raw,u = solve(o,valid,v,h,trim)
        if label=='B':
            np.testing.assert_allclose(o,means,atol=2e-10,rtol=0)
            np.testing.assert_allclose(raw,z['raw']*np.array([1,-1,-1,1,1]),atol=2e-10,rtol=0)
            raw = z['raw']*np.array([1,-1,-1,1,1])
            u = units(z['request'][::8])
            o = means
        both = valid & (means[:,3]>0)
        delta = (o-means)[:,[3,5,4]]
        terms = delta[:,None,:]*np.array([[-.40,.35,-.04],[-.56,-1.08,-.55]])
        total = terms.sum(2)
        cancel = abs(terms).sum(2)-abs(total)
        residual = total-(raw[:,:2]-out.get('B_raw',raw)[:,:2])
        assert abs(residual[both]).max()<1e-11
        detail = np.concatenate([terms,total[:,:,None],cancel[:,:,None],residual[:,:,None]],2)
        detail[~both] = np.nan
        out.update({label+'_obs':o,label+'_win':np.c_[l,b,valid,l-true,b-q],
                    label+'_raw':raw,label+'_u':u,label+'_terms':detail})

    branch('B')
    for k in ('Si','S','Sh'):
        branch(k,s=k)
    for k in ('P','Ph','Pu','Pl'):
        branch(k,p=k)
    for k in ('V50','V10','Vh','air'):
        branch(k,speed=k)
    branch('SP','S','P')
    branch('J','S','P','V10')
    branch('noS','','P','V10')
    branch('noP','S','','V10')
    branch('noV','S','P','truth')
    for label in ('C','Ch'):
        out[label+'_dispatch'] = np.column_stack(dispatch(end,label=='Ch'))
    np.savez(CACHE/(name+'.npz'),**out)
    pd.DataFrame(clocks).to_csv(CACHE/(name+'.csv'),index=False)


if __name__=='__main__':
    with Pool(6) as pool:
        pool.map(scenario,JOBS)
    pd.concat([pd.read_csv(x) for x in sorted(CACHE.glob('*-*.csv'))]).to_csv(
        D/'clocks.csv',index=False,float_format='%.9g')
