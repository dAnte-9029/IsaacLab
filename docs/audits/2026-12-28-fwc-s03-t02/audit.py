"""Read only T02 poses, C0 configuration and C1 simulation archives."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from flapping_bot.physics.tail_aero import TailAeroCfg, TailAeroModel

D = Path(__file__).resolve().parent
A = D.parent
C0 = json.loads((A/'2026-12-22-c0/plant.json').read_text())
COM = np.array(C0['com'][0][:3])
NAMES = ['left_tail','right_tail','rudder']
AX = np.eye(3)[[1,1,2]]
HINGE = np.array([[-.5365,.15,-.00335],[-.5365,-.15,-.00335],[-.5045,0,-.00085]])
STEP = np.pi/180
DELTA = np.vstack(([0,0,0], np.repeat([[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,-1,0]],2,0)))
DELTA[2::2] *= -1
LABEL = ['0']+[c+s for c in 'LRrsd' for s in '+-']
err = {}


def check(key, x, tol):
    value = np.max(np.abs(x))
    err[key] = max(err.get(key,0), value)
    assert value <= tol, (key,value,tol)


def table(name, header, rows):
    with (D/(name+'.csv')).open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([v if isinstance(v,str) else format(v,'.9g') for v in row])


def markers():
    for name in NAMES:
        path = Path('source/isaaclab_assets/data/flapping_bot/robots/flap_robot_552/meshes')/(name+'.STL')
        points = np.fromfile(path,'3f4,(3,3)f4,u2',offset=84)['f1'].reshape(-1,3)
        edge = np.unique(points[points[:,0]==points[:,0].min()],axis=0)
        assert len(edge)==4
        yield edge.astype(float).mean(0)


def rot(quat):
    return Rotation.from_quat(quat.reshape(-1,4)).as_matrix().reshape(*quat.shape[:-1],3,3)


def mul(m,v):
    return (m @ np.asarray(v)[...,None])[...,0]


def angles(c):
    return np.arctan2(np.sum(np.cross([-1.,0,0],c)*AX,-1),-c[...,0])


def geometry():
    z = np.load(D/'local/poses.npz')
    edge = np.array(list(markers()))
    h = AX*(edge*AX).sum(1)[:,None]
    rows = []
    check('decode_rad',z['decoded'][:,[2,3,1]]-STEP*DELTA,2e-7)
    for tag in ['static',*map(str,range(9))]:
        p = z[tag+'pose'].astype(float)
        R = rot(p[...,3:])
        inv = R[:,:1].swapaxes(-1,-2)
        rel = inv @ R[:,1:]
        link = mul(inv,p[:,1:,:3]-p[:,:1,:3])
        check('hinge_m',link-HINGE,2e-5)
        check('com_m',p[...,:3]+mul(R,z[tag+'offset'])-z[tag+'com'],2e-5)
        check('axis',mul(rel,AX)-AX,2e-6)
        te = link+mul(rel,edge)
        c = te-link-mul(rel,h)
        c /= np.linalg.norm(c,axis=-1,keepdims=True)
        q = z[tag+'q']
        if tag=='static':
            zero = te[0]
            measured = angles(c)
            check('static_rad',q-STEP*DELTA,2e-7)
        check('pose_rad',angles(c)-q,2e-6)
        check('args_rad',z[tag+'arg']-q,2e-7)
        check('target_rad',z[tag+'target']-STEP*DELTA,2e-7)
        if tag in ['static','0','8']:
            for i,label in enumerate(LABEL):
                for j,name in enumerate(NAMES):
                    rows.append([tag,label,name,z['action'][i,[2,3,1][j]],z[tag+'target'][i,j]/STEP,
                                 q[i,j]/STEP,z[tag+'arg'][i,j]/STEP,angles(c)[i,j]/STEP,
                                 *c[i,j],*((te[i,j]-zero[j])*1000)])
    table('geometry','step case link action targetDeg jointDeg argDeg teDeg cx cy cz dxMM dyMM dzMM',rows)
    return measured,z['ids']


def states(measured,ids):
    yield 'U',0,np.array([8.7,0,0]),np.zeros(3),np.zeros(3),measured,None
    inputs = list(csv.DictReader((A/'2026-12-26-t04/inputs.csv').read_text().splitlines()))
    for speed,folder in [('8.7','870'),('9.25','925')]:
        spec = json.loads((A/f'2026-12-22-c1a/{speed}.json').read_text())
        with np.load(f'logs/c1a_1222/trial{folder}/run_{speed}.npz') as z:
            check('request',z['request'][0,0]-spec['command'],2e-6)
            for row in inputs:
                if row['channel']!='hold' or row['V']!=speed:
                    continue
                k = round(float(row['start'])*480)
                phase = float(z['phase'][k,0])
                check('phase_rad',phase-float(row['phase']),2e-6)
                assert not z['wind'][k,0].any()
                v,w = [z[t][k,0].astype(float) for t in ('air','omega')]
                base = z['joint'][k,0,[3,4,2]].astype(float)
                R = rot(np.roll(z['bframe'][k,0,ids],-1,axis=-1))
                g = angles(mul(R[0].T@R[1:],[-1.,0,0]))
                check('archive_pose_rad',g-base,2e-6)
                yield speed+'_'+str(k),phase,v,w,base,g+measured-measured[0],z['parts'][k,0,2]


CFG = TailAeroCfg(fixed_horizontal_effectiveness=.5,elevon_effectiveness=1.2)
assert str(CFG)==C0['tail']
MODEL = TailAeroModel(CFG,'cpu')
SURF = [CFG.fixed_horizontal,CFG.left_elevon,CFG.right_elevon,CFG.fixed_vertical,CFG.rudder]


def planar(s, v, w, angle):
    """2-D components in forward and positive-lift axes, independent of Torch."""
    arm = np.array(s.lever_arm_body)-COM
    local = v+np.cross(w,arm)
    n = np.array([0.,-1,0]) if s in SURF[3:] else np.array([0.,0,1])
    u,b = local[0],local@n
    speed = np.hypot(u,b)
    q = .6125*speed**2
    ex = np.array([1.,0,0])
    incoming = -(u*ex+b*n)/speed
    normal = (u*n-b*ex)/speed
    chord = -np.cos(angle[:,None])*ex+np.sin(angle[:,None])*n
    phi = np.arctan2(-b,u)-angle
    raw = np.arctan2(np.sin(phi),np.clip(np.cos(phi),-1+1e-6,1-1e-6))
    alpha = np.clip(raw,-25*STEP,25*STEP)
    gain = [.5,1.2,1.2,1,1][SURF.index(s)]
    cl = gain*s.cl_alpha_per_rad*alpha[:,None]
    force = q*s.area*(cl*normal+(s.cd0+s.cd_k*cl**2)*incoming)
    x,y,z = arm
    a,b,c = force.T
    moment = np.stack([y*c-z*b,z*a-x*c,x*b-y*a],1)
    check('shift',moment+np.cross(COM,force)-np.cross(s.lever_arm_body,force),1e-12)
    return arm,local,incoming,normal,q,chord,raw,alpha,np.c_[force,moment]


def production(v,w,joints):
    def batch(x):
        return torch.tensor(x).expand(11,3)
    kw = dict(root_lin_vel_b=batch(v),root_ang_vel_b=batch(w),base_com_pos_b=batch(COM),
              left_elevon_rad=torch.tensor(joints[:,0]),right_elevon_rad=torch.tensor(joints[:,1]),
              rudder_rad=torch.tensor(joints[:,2]))
    return MODEL.compute_surface_results(**kw),np.hstack(MODEL.compute_wrench(**kw))


def audit():
    loads,flow,pairs = [],[],[]
    for state,phase,v,w,base,g,archive in states(*geometry()):
        joints = base+STEP*DELTA
        for mode in ['C1','G']:
            # G uses the measured hinge angle directly in planar(). Feed the
            # inverse mapping to production only as a second implementation check.
            results,net = production(v,w,joints if mode=='C1' else -g)
            if archive is not None and mode=='C1':
                check('archive_wrench',net[0]-archive,1e-5)
            total = np.zeros_like(net)
            for s,res,j in zip(SURF,results,[None,0,1,None,2]):
                assert res.name==s.name
                geom = np.zeros(11) if j is None else g[:,j]
                angle = geom if mode=='G' or j is None else -joints[:,j]
                arm,local,inc,n,q,ch,raw,alpha,fm = planar(s,v,w,angle)
                if mode=='C1':
                    flow.append([state,phase,s.name,*v,*w,*arm,*local,*inc,*n,q])
                for key,calc,ref in [('chord',ch,res.chord_axis_b),('local',local,res.local_velocity_b),
                                     ('proj',-inc*np.sqrt(q/.6125),res.projected_velocity_b),
                                     ('qPa',q,res.dynamic_pressure_pa),('raw',raw,res.alpha_raw_rad),
                                     ('alpha',alpha,res.alpha_rad),('F',fm[:,:3],res.force_b),
                                     ('M',fm[:,3:],res.moment_b_about_com)]:
                    check(key,calc-ref.numpy(),1e-11)
                if mode=='C1':
                    fm = np.hstack([res.force_b,res.moment_b_about_com])
                total += fm
                for i,label in enumerate(LABEL):
                    if i and (j is None or DELTA[i,j]==0):
                        continue
                    loads.append([state,mode,label,s.name,geom[i]/STEP,angle[i]/STEP,*ch[i],
                                  raw[i]/STEP,alpha[i]/STEP,*fm[i]])
                if j is not None:
                    differences(pairs,state,mode,s.name,fm,j)
            check('sum',total-net,1e-11)
            for label,row in zip(LABEL,total):
                loads.append([state,mode,label,'all',*(['']*7),*row])
            differences(pairs,state,mode,'all',total,None)
    assert len(flow)==45
    table('flow','state phase face vx vy vz p q r rx ry rz ux uy uz ix iy iz nx ny nz Pa',flow)
    table('loads','state model case face geoDeg effDeg cx cy cz rawDeg clipDeg Fx Fy Fz Mx My Mz',loads)
    cols = 'Fx Fy Fz Mx My Mz'.split()
    table('pairs','state model channel face '+' '.join(k+t for k in ['odd','even','perRad'] for t in cols),pairs)
    print(err)


def differences(rows,state,mode,name,fm,j):
    for i in range(1,11,2):
        if j is not None and DELTA[i,j]==0:
            continue
        odd = (fm[i]-fm[i+1])/2
        even = (fm[i]+fm[i+1])/2-fm[0]
        rows.append([state,mode,LABEL[i][0],name,*odd,*even,*(odd/STEP)])


if __name__=='__main__':
    audit()
