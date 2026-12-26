"""Full-development T02 estimator and frozen inference."""
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

import t02_drive as drive
import t02_motion as motion
import t02_prepare as prep
import t05_data as data

HORIZONS = ['100','200','500','1000']
Y = motion.Y


def ridge(x,y,w):
    mu = w@x
    sd = np.sqrt(w@((x-mu)**2)).clip(1e-6)
    z = (x-mu)/sd
    beta = np.linalg.solve((z.T*w)@z+.1*np.eye(z.shape[1]),(z.T*w)@y)
    return np.vstack([mu,sd]),np.vstack([w@y,beta])


def predict(x,norm,coef):
    return coef[0]+((x-norm[0])/norm[1])@coef[1:]


def fit(tab,obs,design):
    g = tab[tab.family.eq('1000')&tab.eligible]
    assert (len(g),g.key.nunique(),g.date.nunique())==(4153,81,13)
    w = drive.weights(g)
    m,y = design['motor'][g.index,:90],design['fit'][g.index]
    def objective(p):
        f = drive.c1(p,m,g.seed.values,g.f0.values)[0][:,1:]
        return w@np.mean((f-y)**2,1)
    init = np.polyfit(g.M,g.f0,1,w=np.sqrt(w))[::-1]
    out = minimize(objective,init,method='Nelder-Mead',bounds=[(None,None),(0,None)],options={'xatol':1e-5})
    assert out.success
    params = dict(ab=out.x)
    counts = {}
    for (axis,h),tr in obs[obs.context & obs.family.isin(HORIZONS)].groupby(['clock','family']):
        assert tr[Y].notna().all().all() and tr.date.nunique()==13
        counts[axis+h] = len(tr)
        x = design['past'][tr.index]
        for name,v in [('H',x),('U',np.c_[x,design['future'][tr.index]])]:
            key = axis+h+name
            params[key+'norm'],params[key+'coef'] = ridge(v,tr[Y].values,drive.weights(tr))
    return params,counts


def motion_errors(obs,past,future,params):
    frames = []
    for (axis,h),g in obs.groupby(['clock','family']):
        x = past[g.index]
        u = future[g.index]
        inputs = dict(H=x,U=np.c_[x,u],Z=np.c_[x,np.zeros_like(u)])
        err = {}
        for name,v in inputs.items():
            key = axis+h+('U' if name=='Z' else name)
            delta = predict(v,params[key+'norm'],params[key+'coef'])-g[Y].values
            delta[~g.context.values] = np.nan
            err.update({name+'_'+col:z for col,z in zip(Y,delta.T)})
        frames.append(pd.concat([g,pd.DataFrame(err,index=g.index)],axis=1))
    return pd.concat(frames)


def describe(obs,past,d):
    obs = obs[obs.clock.eq('source')].copy()
    for label,h in [('diff','500'),('motor','1000')]:
        g = obs[obs.family.eq(h)&obs.labels.str.contains(label+'[+-]')].copy()
        if g.empty:
            continue
        v = past[g.index].reshape(len(g),4,20)
        for j,name in enumerate('north0 east0 down0 u0 v0 w0 bank theta P Q R hz motor L Rt rud air refRoll refPitch refYaw'.split()):
            g[name],g['trend'+name] = v[:,0,j],v[:,2,j]
        g['trendD'] = (g.trendRt-g.trendL)/2
        g['trendS'] = (g.trendRt+g.trendL)/2
        g['hallOK'] = g.phase0.notna()
        g['positive'] = g[label+'_mean']>0
        q = d['q']
        yaw = np.unwrap(Rotation.from_quat(q[['q[1]','q[2]','q[3]','q[0]']]).as_euler('xyz')[:,2])
        g['yaw'] = np.degrees(np.interp(g.stop,prep.clock(q),yaw)-np.interp(g.t,prep.clock(q),yaw))
        g.loc[~g.attOK,'yaw'] = np.nan
        g['coupling'] = g.roll-g.intP
        yield g.assign(label=label)


def score(d,r,x,params,save):
    def read(k,names):
        assert k==r['key']
        return {name:d[name] for name in names.split()}
    with ExitStack() as stack:
        for module in [drive,motion,prep]:
            stack.enter_context(patch.object(module,'read',read))
        g,m,_,past,future,_ = prep.prepare(data.windows(x))
        save('windows',g)
        drive.design = dict(motor=m)
        drive.params = pd.DataFrame([params['ab']],index=[r['flight_date']],columns=['a','b'])
        active = g[g.available].copy()
        if len(active):
            save('drive',pd.concat(drive.predict(active,False)))
        obs,checks,_ = motion.observations(g[g.family.isin(HORIZONS)])
        for col in ['integrated','error','rollError','eulerError','qGap','wGap']:
            obs['intP' if col=='integrated' else col] = np.nan
        if checks:
            c = pd.DataFrame(checks).rename(columns={'integrated':'intP'}).set_index(['clock','index'])
            for col in ['intP','error','rollError','eulerError','qGap','wGap']:
                obs[col] = c[col].reindex(pd.MultiIndex.from_arrays([obs.clock,obs.index])).values
        save('motion',motion_errors(obs,past,future,params))
        for frame in describe(obs,past,d):
            save(frame.label.iloc[0],frame)
        return g,past,future
