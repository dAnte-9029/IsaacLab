"""SI. NWU ground and FLU body. Runtime inertias in link frames."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

work = Path('logs/fwc_s06_t01')
base = Path('logs/fwc_s05_t01')
meta = json.loads((base/'check/plant.json').read_text())
mass = np.array(meta['mass'])
m = mass.sum()
com = np.array(meta['com'])[:, :3]
inertia = np.array(meta['inertia']).reshape(6,3,3)
sign = np.array([1.,-1,-1])
dt = 1/480
axis = np.eye(3)[[1,0,1,0,2]]
piv = np.array([[-.5365,.15,-.00335],[0,.056,0],[-.5365,-.15,-.00335],
                [0,-.056,0],[-.5045,0,-.00085]])
order = [3,0,4,1,2]
cross = np.cross
close = np.testing.assert_allclose

def tr(a):
    return a.swapaxes(-1,-2)

def mv(a,x):
    return (a@x[...,None])[...,0]

def rot(q):
    return Rotation.from_quat(np.roll(q,-1,-1)).as_matrix()

def fk(A,v,w,j,dj):
    """v at A in world, w in body. Positions relative to A."""
    n = len(A)
    angle = j[:,order]+[0,-.019391,0,.019391,0]
    T = np.broadcast_to(np.eye(3),(n,6,3,3)).copy()
    T[:,1:] = Rotation.from_rotvec((angle[...,None]*axis).reshape(-1,3)).as_matrix().reshape(n,5,3,3)
    arm = mv(T,com)
    rel = np.zeros_like(arm)
    rel[:,1:] = dj[:,order,None]*axis
    u = cross(rel,arm)
    arm[:,1:] += piv
    R = A[:,None]@T
    return (mv(A[:,None],arm),v[:,None]+mv(A[:,None],cross(w[:,None],arm)+u),
            mv(A[:,None],w[:,None]+rel),R,mv(A[:,None],rel),mv(A[:,None],u))

def book(x,v,w,R,rel,u,A):
    M = mass[:,None]
    C = (x*M).sum(1)/m
    P = (v*M).sum(1)
    r = x-C[:,None]
    I = R@inertia@tr(R)
    spin = mv(I,w).sum(1)
    orbit = cross(r,M*(v-P[:,None]/m)).sum(1)
    H = spin+orbit
    h = (mv(I,rel)+cross(r,M*(u-(M*u).sum(1)[:,None]/m))).sum(1)
    il = I.sum(1)+np.einsum('i,nij,nik->njk',mass,r,r)*(-1)
    il += np.eye(3)*((r*r*M).sum((1,2)))[:,None,None]
    b = -np.linalg.inv(tr(A)@il@A)[:,1]
    L = mv(A,b)
    return dict(inv=np.linalg.inv(il),C=C,P=P,H=H,h=h,b=b,L=L,spin=spin,orbit=orbit,Z=H-h)

def impulse(force):
    return np.vstack([np.zeros(force.shape[1]),force.cumsum(0)*dt])

def evaluate(z,wind):
    A = rot(z['quat'])
    v = z['link_velocity']+wind*sign
    x = z['position']+np.arange(len(v))[:,None]*dt*wind*sign
    state = fk(A,v,z['omega'],z['joint'],z['joint_velocity'])
    y = book(*state,A)
    y.update(A=A,v=v,x=x,arm=state[0][:,0]-y['C'])
    for key,field in [('net','total'),('tail','tail')]:
        f,t = np.split(z[field],2,axis=1)
        F = mv(A[:-1],f)
        K = mv(A[:-1],t)+cross(y['arm'][:-1],F)
        y[key] = np.c_[F,K]
    g = m*np.array(meta['gravity'])
    J = impulse(y['net']+np.r_[g,g*0])
    y.update(J=J[:,:3],K=J[:,3:])
    O = x+y['C']-x[0]
    fixed = y['H']+cross(O,y['P'])
    y['fixed'] = fixed-fixed[0]-impulse(y['net'][:,3:]+cross(O[:-1],y['net'][:,:3]+g))
    for k,l in [('P','J'),('H','K')]:
        y['e'+k] = y[k]-y[k][0]-y[l]
    return y
