"""T04 paired response in FRD. Time and independent phase crossings stay separate."""
import json
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from score import T, ROOT, state, save, read, first, sections, point
from t04_tables import curve, metrics

names = metrics+['offset']
horizons = ['100','200','500','1000','b1','b2','b3']
channels = ['hold','s+','s-','d+','d-','r+','r-']
budget = dict(roll=.05,course=.05,dp=np.radians(.30),offset=.025)


def response(y):
    return np.c_[curve(y),y[0,1]-y[:,1]]


def samples(y):
    c = response(y)
    t = np.r_[48,96,240,480,sections(y[:,-1])[1:4]]
    x = np.stack([point(c,i) for i in t])
    return c,x,abs(x-CubicSpline(np.arange(len(c)),c)(t)),t


def paired(x):
    p,m = x[1::2]-x[0],x[2::2]-x[0]
    return np.stack([p,m,(p-m)/2,(p+m)/2],axis=1)


def screening(x):
    return {k+'Over':abs(x[names.index(k)])>lim for k,lim in budget.items()}


def crossings(x,threshold):
    idx = np.flatnonzero(abs(x)>threshold)
    changes = idx[1:][np.sign(x[idx[1:]])!=np.sign(x[idx[:-1]])]
    return ' '.join(map(str,changes))


def row(x):
    return dict(zip(names,x))


def run():
    g = read('pulse')
    old = dict(np.load(ROOT/'logs/t04_r01/pulse/flight.npz'))
    hist = pd.read_csv(T.parent/'2026-12-26-t04/noise.csv')
    eligible = json.loads((T/'local/eligible.json').read_text())
    pairs,noise,init,peaks,screen = [],[],[],[],[]
    for n,v in enumerate(eligible):
        base = n*28
        ref = ['8.7','9.25'].index(v)*52
        for j in range(4):
            k = 32*j
            tag = dict(V=v,step=k)
            ids = np.arange(7)+base+7*j
            prev = np.array([0,3,4,5,6,7,8])+ref+13*j
            assert (g['starts'][ids]*8==k).all() and (old['starts'][prev]*8==k).all()
            def window(z,i):
                return state(z,i)[k:k+481]
            Y = np.stack([window(g,i) for i in ids])
            C = np.stack([window(old,i) for i in prev])
            assert not old["flags"][k:k+480,prev].any()
            assert not g["limited"][:k+480,ids].any()
            spread_row = {}
            for key in ("position","velocity","quat","omega","joint","joint_velocity","history","phase","frequency"):
                spread = np.ptp(g[key][k,ids],axis=0)
                assert np.isfinite(spread).all()
                spread_row["init_"+key] = spread.max()
            for i,name in enumerate(channels):
                req = g['request'][:,ids[i]]-g['request'][:,ids[0]]
                expected = np.zeros_like(req)
                if i:
                    expected[k:k+96,(i+1)//2] = np.radians(1 if i%2 else -1)
                np.testing.assert_allclose(req,expected,atol=3e-7)
                stop = first(g['flags'][:k+480,ids[i]])
                match = C[[0,2,1,4,3,6,5][i]]
                gap = Y[i,0]-match[0]
                angles = abs(Y[i,:,29:32]+match[:,29:32])
                init.append(dict(**tag,channel=name,phase=Y[i,0,-1],valid=(stop-1 if stop else k+480)/480,
                                 pos=max(abs(gap[:3])),vel=max(abs(gap[3:6])),att=max(abs(gap[6:9])),
                                 rate=max(abs(gap[9:12])),wing=max(abs(gap[27:29])),servo=max(angles[0]),
                                 **dict(zip(['rud','left','right'],angles.max(0)))))
                if stop:
                    save(init,'starts')
                    raise RuntimeError('censored')
            def hold(z,start,stride):
                return np.ptp([response(window(z,start+i*stride)) for i in range(4)],axis=0).max(0)
            ng,nc = hold(g,base,7),hold(old,ref,13)
            historical = hist[(hist.V==float(v))&(hist.quarter==j)][metrics].values[0]
            for name,x in [('G',ng),('C1',nc),('T04_1.2s',np.r_[historical,np.nan])]:
                noise.append(dict(**tag,kind=name,**(spread_row if name=="G" else {}),**row(x)))
            nc[:-1] = np.maximum(nc[:-1],historical)
            def pack(data):
                return [np.stack(items) for items in zip(*(samples(y) for y in data))]
            cg,xg,ig,tg = pack(Y)
            cc,xc,ic,tc = pack(C)
            for label,err in [('G',ig),('C1',ic)]:
                for h,x in zip(horizons[4:],err.max(0)[4:]):
                    noise.append(dict(**tag,kind=label+'Spline'+h,**row(x)))
            for a,axis in enumerate("sdr"):
                gp,cp = paired(xg)[a],paired(xc)[a]
                diff = gp-cp[[1,0,2,3]]*np.array([1,1,-1,1])[:,None,None]
                # Compare measured hinge motion after mapping the old sign to G.
                diff[:,:,17:20] = 2*gp[:,:,17:20]-diff[:,:,17:20]
                for m,kind in enumerate(['+','-','odd','even']):
                    signal = paired(cg)[a,m]
                    opposite = paired(cc)[a,[1,0,2,3][m]]
                    residual = signal+opposite if m==2 else signal-opposite
                    same = signal-paired(cc)[a,m]
                    attr = dict(**tag,axis=axis,kind=kind)
                    for u,h in enumerate(horizons):
                        time = tg[1+2*a+m,u]/480 if m<2 else np.nan
                        if axis=="d":
                            x = gp[m,u]-cp[m,u]
                            screen.append(dict(**attr,h=h,model="same",**{key:x[names.index(key)] for key in budget},**screening(x)))
                        for label,x,floor in [('G',gp[m,u],ng),('cross',diff[m,u],ng+nc)]:
                            clear = abs(x)>3*floor
                            pairs.append(dict(**attr,h=h,model=label,time=time,
                                              clear=' '.join(np.array(names)[clear]),**row(x)))
                            if axis=='d':
                                screen.append(dict(**attr,h=h,model=label,**{key:x[names.index(key)] for key in budget},**screening(x)))
                    if axis=='d':
                        for label,z in [('G',signal),("cross",residual),("same",same)]:
                            screen.append(dict(**attr,h="peak",model=label,**{key:abs(z[:,names.index(key)]).max() for key in budget},**screening(abs(z).max(0))))
                    for metric in ['dp','q','r','roll','pitch','yaw','course','offset']:
                        i = names.index(metric)
                        y = signal[:,i]
                        peak = abs(y).argmax()
                        peaks.append(dict(**attr,metric=metric,peak=y[peak],stepPeak=peak,
                                          postMin=y[96:].min(),postMax=y[96:].max(),
                                          crossMax=abs(residual[:,i]).max(),
                                          zero=" ".join(map(str,1+np.flatnonzero(y[1:]*y[:-1]<0))),switch=crossings(y,3*ng[i])))
    for data,name in [(pairs,'pairs'),(noise,'noise'),(init,'starts'),(peaks,'peaks'),(screen,'screen')]:
        save(data,name)


if __name__=='__main__':
    run()
