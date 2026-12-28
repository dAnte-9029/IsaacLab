"""R01 windows, times relative to pulse onset in physical steps."""
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from score import read, state
from c1b3 import beat
from c1a_math import sections, point
from mirror import R


def rates(y):
    phi, theta = np.radians(y[:,6]), np.radians(y[:,16])
    p,q,r = (y[:,9:12]*[1,-1,-1]).T
    return np.degrees(np.c_[p+(q*np.sin(phi)+r*np.cos(phi))*np.tan(theta),p])


def response(z,i,k):
    y = state(z,i)[:k+481]
    u = rates(y)
    u -= u[k].copy()
    ph = y[:,-1,None]
    feedback = []
    for j in range(k,k+481,8):
        sl = slice(max(0,j-199),j+1)
        v = beat(ph[sl],u[sl,None,:])
        feedback.append([np.nan]*2 if v is None else v[0])
    t = np.r_[48,96,240,480,sections(ph[k:,0])[1:4]]
    return u[k:], np.array(feedback), np.array([point(u[k:],j) for j in t])


def lateral(z,i):
    w = slice(32,513)
    pos = z['position'][32,i,1]-z['position'][w,i,1].astype(float)
    v = -z['link_velocity'][w,i,1].astype(float)
    return np.c_[pos,cumulative_trapezoid(v,dx=1/480,initial=0)]*1000


def run():
    g = read('pulse')
    c = dict(np.load('logs/t04_r01/pulse/flight.npz'))
    rows, lat = [], []
    for n,V in enumerate((8.7,9.25)):
        for j in range(4):
            k = 32*j
            def pair(z,i,m):
                assert z['starts'][i]*8==k and z['starts'][i+m]*8==k
                return [x-y for x,y in zip(response(z,i+m,k),response(z,i,k))]
            for sign in range(2):
                a = pair(g,n*28+j*7,3+sign)
                for label,ref in [('G',None),('same',5+sign),('mirror',6-sign)]:
                    x,f,h = a if ref is None else [u-v for u,v in zip(a,pair(c,n*52+j*13,ref))]
                    row = dict(V=V,start=k,d=1-2*sign,comparison=label)
                    for prefix,b,dt in [('step',x,1),('feedback',f,8)]:
                        for col,v in zip(['Euler','dp'],b.T):
                            key = prefix+col
                            peak = np.nanargmax(abs(v))
                            hit = np.flatnonzero(abs(v)>.30)
                            row[key],row[key+'At'] = v[peak],peak*dt
                            row[key+'First'] = hit[0]*dt if len(hit) else None
                        row[prefix+'Available'] = np.flatnonzero(np.isfinite(b[:,0]))[0]*dt
                    for tag,v in zip('100 200 500 1000 b1 b2 b3'.split(),h):
                        row['Euler'+tag],row['dp'+tag] = v
                    rows.append(row)
    def spread(z,stride):
        return np.ptp([lateral(z,i*stride) for i in range(4)],axis=0).max(0)
    floor = 3*(spread(g,7)+spread(c,13))
    for name,i,j in [('s+',8,17),('rud-',13,20)]:
        u,v = lateral(g,i)-lateral(g,7),lateral(c,j)-lateral(c,13)
        for m,kind in enumerate(['position','integral']):
            delta = u[:,m]-v[:,m]
            peak = abs(delta).argmax()
            for tag,k in [('peak',peak),('positionPeak',abs(u[:,0]-v[:,0]).argmax()),('end',480)]:
                lat.append(dict(channel=name,kind=kind,at=tag,step=k,G=u[k,m],old=v[k,m],
                                gap=delta[k],triple=floor[m],clear=abs(delta[k])>floor[m]))
    pd.DataFrame(rows).to_csv(R/'roll.csv',index=False,float_format='%.8g')
    pd.DataFrame(lat).to_csv(R/'lateral.csv',index=False,float_format='%.8g')
    print(pd.DataFrame(rows).groupby('comparison')[['stepEuler','feedbackEuler','stepdp','feedbackdp']].agg(
        lambda x:(sum(abs(x)>.3),max(abs(x)))).to_string())


if __name__=='__main__':
    run()
