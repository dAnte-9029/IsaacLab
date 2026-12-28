"""Trace the lateral position outlier against link velocity and angular impulse."""
import numpy as np
from scipy.integrate import trapezoid
from c1a_analyze import impulses
from score import T, ROOT, read, save, state
from c1a_math import xyz


def trace(z,i,model):
    k = 32
    y = state(z,i)[k:k+481]
    r = xyz(z['quat'][k,i]).as_matrix()
    rotate = np.diag([1,-1,-1])@r.T
    data = impulses(z,i,dict(case=model,goal=i),[k,k+480],T/'local')[0] if 'bpos' in z else {}
    out = dict(offset=y[0,1]-y[-1,1],
               integrated=-trapezoid(z['link_velocity'][k:k+481,i,1].astype(float),dx=1/480))
    sl = slice(k,k+480)
    R = xyz(z['quat'][sl,i]).as_matrix()
    arm = z['root_com'][sl,i]-z['system_com'][sl,i]
    parts = z['parts'][sl,i].astype(float)
    F = np.einsum('tij,tkj->tki',R,parts[:,:,:3])
    tau = np.einsum('tij,tkj->tki',R,parts[:,:,3:])+np.cross(arm[:,None],F)
    for key,h in zip(['left','right','tail','body'],tau.sum(0)/480):
        out.update({key+c:v for c,v in zip('xyz',rotate@h)})
    if not data:
        return out
    for part in ['change','error']:
        h = rotate@np.array([data[part+'_H'+c] for c in 'xyz'])
        out.update({part+c:v for c,v in zip('xyz',h)})
    return out


def run():
    rows = []
    for model,z,i,j in [('G',read('pulse'),8,7),('C1',dict(np.load(ROOT/'logs/t04_r01/pulse/flight.npz')),17,13)]:
        a,b = [trace(z,s,model) for s in (i,j)]
        rows.append(dict(model=model,**{k:a[k]-b[k] for k in a}))
    save(rows,'lateral')


if __name__=='__main__':
    run()
