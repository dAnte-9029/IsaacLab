"""Observation closure and conditional, day-out linear motion predictions."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R,Slerp
from t02_data import TMP,save,read,s,pairs
from t02_prepare import valid,clock,held
from t02_drive import weights

Y = 'p roll r course side height q pitch front tas climb north east'.split()


def rollrate(w,ang):
    phi,theta = ang[:,:2].T
    return w[:,0]+np.tan(theta)*(w[:,1]*np.sin(phi)+w[:,2]*np.cos(phi))


def closure(d,g,src=True):
    q,w = d['q'],d['w']
    qt,wt = [clock(v) if src else v.timestamp_us.values for v in [q,w]]
    qr = R.from_quat(q[['q[1]','q[2]','q[3]','q[0]']].values)
    rate = w.iloc[:,2:5].values
    out = []
    for r in g.itertuples():
        a,b = r.t,r.stop
        ids = np.arange(wt.searchsorted(a,'right'),wt.searchsorted(b))
        times = np.r_[a,wt[ids],b]
        vel = np.stack([np.interp(times,wt,x) for x in rate.T],1)
        dt = np.diff(times)*1e-6
        steps = R.from_rotvec((vel[1:]+vel[:-1])*.5*dt[:,None])
        ix = slice(qt.searchsorted(a,'right')-1,qt.searchsorted(b)+1)
        meas = Slerp(qt[ix],qr[ix])(times)
        pred = meas[0]
        for step in steps:
            pred = pred*step
        ang = meas.as_euler('xyz')
        roll = ang[-1,0]-ang[0,0]
        out.append(dict(index=r.Index,clock='source' if src else 'pub',n=len(ids),
                        error=np.degrees((pred.inv()*meas[-1]).magnitude()),
                        rollError=np.degrees(pred.as_euler('xyz')[0]-ang[-1,0]),
                        eulerError=np.degrees(np.trapz(rollrate(vel,ang),times*1e-6)-roll),
                        integrated=np.degrees(np.trapz(vel[:,0],times*1e-6)),
                        wGap=dt.max()*1000,qGap=np.diff(qt[ix]).max()/1000))
    return out


def observations(g):
    d = read(g.key.iloc[0],'p q w vert tas state m s')
    p,q,w,air = [d[n] for n in ['p','q','w','tas']]
    nt,u,_ = s.tape(d['m'],d['s'])
    du = pairs.coords(u)[:,2]
    starts = g[(g.family=='500') & g.labels.str.contains('diff[+-]')]
    onset = []
    for r in starts.itertuples():
        i,j = nt.searchsorted(r.t,'right')-1,nt.searchsorted(r.stop)
        rel = du[i:j]-du[i]
        edges = np.r_[r.t,nt[i+1:j],r.stop]
        for sign in [-1,1]:
            z = np.diff(np.r_[0,rel*sign>=.1,0])
            a,b = edges[np.where(z>0)],edges[np.where(z<0)]
            onset.extend((r.Index,x) for x,y in zip(a,b) if y-x>=100000)
    frames = []
    checks = []
    curves = []
    for src in [True,False]:
        pt,qt,wt = [clock(v) if src else v.timestamp_us.values for v in [p,q,w]]
        at = air.timestamp_us.values
        x = g.copy()
        a,b = x.t.values,x.stop.values
        okq = valid(qt,a,b,40000,np.diff(q.quat_reset_counter)!=0)
        okw = valid(wt,a,b,30000)
        okp = valid(pt,a,b,40000,(p.filter(regex='reset_counter|ref_timestamp').diff().iloc[1:]!=0).any(axis=1).values)
        x['attOK'],x['rateOK'],x['posOK'] = okq,okw,okp
        def sample(t):
            def get(ts,y):
                return np.interp(t,ts,y,left=np.nan,right=np.nan)
            ang = np.unwrap(R.from_quat(q[['q[1]','q[2]','q[3]','q[0]']].values).as_euler('xyz'),axis=0)
            eul = np.stack([get(qt,v) for v in ang.T],1)
            v = np.stack([get(pt,p[n]) for n in ['vx','vy','vz']],1)
            body = R.from_euler('xyz',eul).inv().apply(v)
            j = at.searchsorted(t,'right')-1
            tas = np.where((j>=0)&(t-at[j]<=200000)&np.isin(air.airspeed_source.values[j],[1,2,3]),
                           air.true_airspeed_m_s.values[j],np.nan)
            return np.c_[get(wt,w['xyz[0]']),np.degrees(eul[:,0]),get(wt,w['xyz[2]']),
                         np.degrees(get(pt,np.unwrap(np.arctan2(p.vy,p.vx)))),body[:,1],-get(pt,p.z),
                         get(wt,w['xyz[1]']),np.degrees(eul[:,1]),body[:,0],tas,-v[:,2],get(pt,p.x),get(pt,p.y)]
        start = sample(a)
        delta = sample(b)-start
        delta[~(okq&okw&okp)] = np.nan
        ids = d['state'].state_publication_us.values.searchsorted(a)
        v = d['state'][s.STATE].values[ids]
        rot = R.from_quat(v[:,[4,5,6,3]])
        dt = (b-a)*1e-6
        after = rot*R.from_rotvec(dt[:,None]*v[:,7:10])
        motion = np.zeros_like(delta)
        motion[:,[1,7]] = np.degrees((after.as_euler('xyz')-rot.as_euler('xyz'))[:,:2])
        motion[:,[8,4]] = (after.inv().apply(v[:,:3])-rot.inv().apply(v[:,:3]))[:,:2]
        motion[:,[11,12,5]] = v[:,:3]*dt[:,None]*[1,1,-1]
        for i,name in enumerate(Y):
            x[name] = delta[:,i]
            x['K_'+name] = motion[:,i]-delta[:,i]
        x['pStart'],x['pEnd'] = start[:,0],start[:,0]+delta[:,0]
        x['clock'] = 'source' if src else 'pub'
        check = (x.family=='500')&(x.labels.str.contains('diff[+-]')|x.labels.eq('small'))&okq&okw
        checks += closure(d,x[check],src)
        if src:
            for mode,times in [('decision',x.loc[check,'t']),('action',pd.Series(dict(sorted(onset,reverse=True))).sort_index())]:
                if not len(times):
                    continue
                ix = times.index
                grid = times.values[:,None]+np.arange(-200000,500001,20000)
                keep = (grid<=x.loc[ix,'stop'].values[:,None])
                val = sample(grid[keep])
                idx,step = np.where(keep)
                curve = pd.DataFrame(val[:,:6],columns=Y[:6])
                curve['id'],curve['ms'],curve['align'] = ix.values[idx],step*20-200,mode
                curves.append(curve)
            for topic,col,n in [('p','vz','vzInt'),('vert','z_deriv','derivInt')]:
                ts = pt if topic=='p' else d[topic].timestamp_us.values
                grid = a[:,None]+(b-a)[:,None]*np.linspace(0,1,101)
                x[n] = -np.trapz(np.interp(grid,ts,d[topic][col],left=np.nan,right=np.nan),grid*1e-6)
        frames.append(x)
    return pd.concat(frames),checks,curves


def ridge(X,y,w,test):
    mu = w@X
    sd = np.sqrt(w@((X-mu)**2)).clip(1e-6)
    z = (X-mu)/sd
    beta = np.linalg.solve((z.T*w)@z+.1*np.eye(z.shape[1]),(z.T*w)@y)
    return w@y+((test-mu)/sd)@beta


def evaluate(x,design):
    # One paired set of folds per duration. Nested and dense rows are prediction only.
    for name in ['H','U']:
        for col in Y:
            x[name+'_'+col] = np.nan
    for h in ['100','200','500','1000']:
        testable = x.family.str.replace('pair','',regex=False).str.split('at').str[-1].eq(h)&x.context
        for day in x.date.unique():
            test = x[testable & x.date.eq(day)]
            train = x[x.family.eq(h)&x.context&x.date.ne(day)]
            assert not set(test.key)&set(train.key)
            for cols in [[n for n in Y if n!='tas'],['tas']]:
                tr = train.dropna(subset=cols)
                w = weights(tr)
                for name in ['H','U']:
                    def features(g):
                        a = design['past'][g.index]
                        return a if name=='H' else np.c_[a,design['future'][g.index]]
                    pred = ridge(features(tr),tr[cols].values,w,features(test))
                    x.loc[test.index,[name+'_'+n for n in cols]] = pred-test[cols].values
    return x


if __name__=='__main__':
    df = pd.read_parquet(TMP/'locked.parquet')
    df = df[~df.family.str.startswith('b') & df.family.ne('2000')]
    with ProcessPoolExecutor(6) as pool:
        obs,checks,curves = zip(*pool.map(observations,[g for _,g in df.groupby('key')]))
    x = pd.concat(obs)
    x.to_parquet(TMP/'observation.parquet')
    pd.DataFrame(sum(checks,[])).to_parquet(TMP/'closure.parquet')
    pd.concat(sum(curves,[])).to_parquet(TMP/'curves.parquet',index=False)
    design = dict(np.load(TMP/'design.npz'))
    pd.concat([evaluate(g.copy(),design) for _,g in x.groupby('clock')]).to_parquet(TMP/'motion.parquet')
