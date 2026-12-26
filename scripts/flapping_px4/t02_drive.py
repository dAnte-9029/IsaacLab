"""Day-out motor prediction. No future measurements enter either integrator."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from t02_data import TMP, OUT, save, read
from t02_prepare import interp,clock

TAU = .0375


def weights(g):
    n = g.groupby('key').key.transform('size')
    k = g.groupby('date').key.transform('nunique')
    return 1/(n*k*g.date.nunique()).to_numpy()


def govern(prev,target):
    return prev+np.clip(target-prev,-2/60,2/60)


def advance(f,target,dt,tau):
    diff = (f-target)*np.expm1(-dt/tau)
    return f+diff,target*dt-tau*diff


def c1(params,m,seed,f0,hold=False):
    targets = np.clip(params[0]+params[1]*m.T,0,5)
    gov = seed.clip(0,5)
    for u in targets[:30]:
        gov = govern(gov,u)
    freq = [f0]
    limited,states = [],[]
    for u in targets[30:]:
        target = targets[30] if hold else u
        limited.append(abs(target-gov)>2/60)
        gov = govern(gov,target)
        states.append(gov)
        freq.append(advance(freq[-1],gov,1/60,TAU)[0])
    return np.array(freq).T,np.array(states).T,np.array(limited).T


def fit(day):
    train = data[(data.date!=day)&data.family.eq('1000')&data.eligible]
    assert train.date.nunique()==12 and not set(train.key)&set(data.key[data.date==day])
    idx = train.index
    m,y = design['motor'][idx,:90],design['fit'][idx]
    w = weights(train)
    def objective(p):
        f = c1(p,m,train.seed.values,train.f0.values)[0][:,1:]
        return w@np.mean((f-y)**2,1)
    init = np.polyfit(train.M,train.f0,1,w=np.sqrt(w))[::-1]
    out = minimize(objective,init,method='Nelder-Mead',bounds=[(None,None),(0,None)],options={'xatol':1e-5})
    assert out.success
    days = data.drop_duplicates('key').date.values
    eq = np.mean([design['eq'][days==d].mean(0) for d in np.unique(days) if d!=day],0)
    coef = np.linalg.solve(eq[:,:3]+1e-6*np.eye(3),eq[:,3])
    assert coef[2]<0
    return dict(day=day,a=out.x[0],b=out.x[1],trainRMSE=np.sqrt(out.fun),n=len(idx),flights=train.key.nunique(),
                b0=coef[0],bu=coef[1],bf=coef[2],tau=-1/coef[2])


def sample(f,target,dt,grid,tau):
    cycles = np.cumsum(np.c_[np.zeros(len(f)),target*dt-tau*np.diff(f)],axis=1)
    i = np.arange(len(f))[:,None]
    j,step = grid
    ff,extra = advance(f[i,j],target[i,j],step,tau)
    return ff,cycles[i,j]+extra


def predict(g,second):
    p = params.loc[g.date.iloc[0]]
    t,a,b = [g[x].values for x in ['t','score','stop']]
    time = a[:,None]+(b-a)[:,None]*np.linspace(0,1,61)
    rel = (time-t[:,None])*1e-6
    f0 = g.f0.values
    records = {}
    if not second:
        records['D0'] = (f0[:,None]+rel*0,rel*f0[:,None])
        for hold in [True,False]:
            f,z,lim = c1([p.a,p.b],design['motor'][g.index],g.seed.values,f0,hold)
            j = np.minimum((rel*60).astype(int),119)
            label = 'D1H' if hold else 'D1U'
            records[label] = sample(f,z,1/60,(j,rel-j/60),TAU)
            g[label+'Limit'] = (lim & (np.arange(120)<((b-t)*60e-6)[:,None])).sum(1)/np.ceil((b-t)*60e-6)
    else:
        m = read(g.key.iloc[0],'m')['m']
        nt = m.timestamp_us.values
        start = nt.searchsorted(t,'right')-1
        last = nt.searchsorted(b)-1
        ids = start[:,None]+np.arange((last-start).max()+1)
        edges = np.minimum(nt[ids.clip(max=len(nt)-1)],b[:,None])
        edges[ids>last[:,None]] = np.broadcast_to(b[:,None],ids.shape)[ids>last[:,None]]
        edges[:,0] = t
        dt = np.diff(np.c_[edges,b])*1e-6
        u = m['control[0]'].values[np.minimum(ids,last[:,None])]
        j = np.minimum(nt.searchsorted(time,'right')-1,last[:,None])-start[:,None]
        step = (time-edges[np.arange(len(g))[:,None],j])*1e-6
        for hold in [True,False]:
            target = -(p.b0+p.bu*(u[:,:1]+0*u if hold else u))/p.bf
            fs = [f0]
            for z,h in zip(target.T,dt.T):
                fs.append(advance(fs[-1],z,h,p.tau)[0])
            records['D2H' if hold else 'D2U'] = sample(np.array(fs).T,target,dt,(j,step),p.tau)
    d = read(g.key.iloc[0],'f e')
    for name in ['source','pub']:
        def value(topic,col):
            r = d[topic]
            return interp(clock(r) if name=='source' else r.availability_us.values,r[col].values,time)
        y = value('f','frequency_hz')
        turns = value('e','total_count')/(4096*g.ratio.iloc[0])
        turns -= turns[:,0:1].copy()
        cols = {}
        if not second:
            cols['consistency'] = np.trapz(y,time*1e-6)-turns[:,-1]
            cols['cycles'] = turns[:,-1]
        for model,(f,c) in records.items():
            cyc = c-c[:,:1]
            err = cyc-turns
            df = (f-f[:,:1])-(y-y[:,:1])
            cols[model+'_hz'] = df[:,-1]
            cols[model+'_terminal'] = f[:,-1]-y[:,-1]
            cols[model+'_turn'] = err[:,-1]
            cols[model+'_rad'] = err[:,-1]*2*np.pi
            cols[model+'_circle'] = np.angle(np.exp(2j*np.pi*err[:,-1]))
            cols[model+'_trajectory'] = np.sqrt(np.mean(df**2,1))
            cols[model+'_path'] = np.sqrt(np.mean(err**2,1))
            target = g.family.map({'b1':1,'b2':2,'b3':3}).to_numpy()
            cols[model+'_cross'] = [np.interp(n,v,x,right=np.nan)-x[-1] if np.isfinite(n) else np.nan
                                    for v,x,n in zip(cyc,rel,target)]
        yield pd.concat([g.assign(clock=name),pd.DataFrame(cols,index=g.index)],axis=1)


if __name__=='__main__':
    data = pd.read_parquet(TMP/'locked.parquet')
    design = dict(np.load(TMP/'design.npz'))
    with ProcessPoolExecutor(6) as pool:
        params = pd.DataFrame(pool.map(fit,sorted(data.date.unique())))
    save(params,"folds")
    params = pd.read_csv(OUT/"folds.csv").set_index("day")
    def compute(second):
        return pd.concat([r for _,g in data[data.available].groupby('key')
                          for r in predict(g.copy(),second)],ignore_index=True)
    path = TMP/'frozen_c1.parquet'
    compute(False).to_parquet(path,index=False)
    first = pd.read_parquet(path)
    second = compute(True)
    keys = ['key','t','clock','family']
    assert first[keys].equals(second[keys])
    pd.concat([first,second.filter(regex='^D2')],axis=1).to_parquet(TMP/'calibrated.parquet',index=False)
