"""Offline FLU point loads. Never instantiate a simulator."""
from account import *
import torch
from check import candidate, a
from flapping_bot.physics.control_aero_3d import (
    ControlAero3D, ControlAero3DConfig, ULLTConfig, added_mass_wrench)
from flapping_bot.physics.control_aero_kinematics import LinkKinematics3D
from flapping_bot.physics.sinusoidal_phase_drive import compute_opposed_wing_kinematics

cfg=ControlAero3DConfig(backend='I3D',twist_amplitude_deg=35.)
assert str(cfg)==meta['config']['control_aero_3d']
assert str(a.MODEL.cfg)==meta['tail'] and meta['config']['tail_elevator_bias_deg']==0
tail=candidate(a.MODEL,'actual_joint_position')
kin=LinkKinematics3D(Path(meta['config']['delaurier_wing_geom_csv']),
    Path('source/isaaclab_assets/data/flapping_bot/robots/flap_robot_552/urdf/flap_robot_552.urdf'),cfg)
model=ControlAero3D(cfg)
parts=['right','left','fixedH','leftE','rightE','fin','rudder','hull']
groups=[[i] for i in range(8)]
groups[:2]=[list(range(j,j+10))+list(range(j+20,j+30)) for j in (0,10)]
groups[2:]=[[i] for i in range(40,45)]+[[45,46,47]]
groups.extend([[i,i+20] for i in range(20)])
names=parts+[side+str(i+1) for side in parts[:2] for i in range(10)]
def group(x):
    return np.stack([x[:,ids].sum(1) for ids in groups],1)
def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32)

def replay(z,y,key):
    A=y['A'][:-1]
    U=tr(A)[:,None]
    j=z['joint'][:-1]
    d=z['joint_velocity'][:-1]
    X,V,W,T,*_=fk(A,z['link_velocity'][:-1],z['omega'][:-1],j,d)
    ids=[4,2]
    origin=X[:,ids]-mv(T[:,ids],com[ids])
    ph=tensor(z['phase'][:-1])
    rate=2*torch.pi*tensor(z['frequency'][:-1])
    alpha=tensor(z['accel'][1:])
    acc=compute_opposed_wing_kinematics(phase_rad=ph,phase_rate_rad_s=rate,
        phase_acceleration_rad_s2=alpha,amplitude_rad=.5128340125083923).common_acceleration_rad_s2
    g,motion,rel=kin.sample(tensor(origin),tensor(T[:,ids]),tensor(X[:,ids]),tensor(V[:,ids]),
        tensor(W[:,ids]),torch.zeros(len(ph),3),ph,rate,alpha,tensor(d[:,[1,0]]),torch.stack([-acc,acc],1))
    loads=model.evaluate(g,motion,tensor(X[:,0]),rel)
    af,ac=added_mass_wrench(g,rel,ULLTConfig())
    def local(x):
        return mv(U,x.numpy())
    f=local(torch.cat([loads.force-af,af],1))
    c=local(torch.cat([0*ac,ac],1))
    r=local(torch.cat([g.quarter_chord_w_m,g.three_quarter_chord_w_m],1)-tensor(X[:,0,None]))
    close(cross(r[:,:20],f[:,:20])+cross(r[:,20:],f[:,20:])+c[:,20:],
          local(loads.moment),atol=2e-6)
    v,w=z['body_velocity'][:-1],z['omega'][:-1]
    close(v,mv(tr(A),z['velocity'][:-1]),atol=1e-5)
    ss=tail.compute_surface_results(root_lin_vel_b=tensor(v),root_ang_vel_b=tensor(w),
        left_elevon_rad=tensor(j[:,3]),right_elevon_rad=tensor(j[:,4]),rudder_rad=tensor(j[:,2]),
        base_com_pos_b=tensor(np.tile(com[0],(len(ph),1))))
    def stack(k):
        return np.stack([getattr(s,k).numpy() for s in ss],1)
    rh=np.broadcast_to(np.array(cfg.body.points_m)-com[0],(len(v),3,3))
    speed=v[:,None]+cross(w[:,None],rh)
    fh=-.5*cfg.rho*np.array(cfg.body.cda_m2)*abs(speed)*speed
    f=np.concatenate([f,stack('force_b'),fh],1)
    r=np.concatenate([r,stack('aerodynamic_center_b_from_com'),rh],1)
    c=np.pad(c,((0,0),(0,8),(0,0)))
    b=group(np.concatenate([f,cross(r,f)+c],2))
    errors={'total':b[:,:8].sum(1)-z['total'],'tail':b[:,2:7].sum(1)-z['tail']}
    if 'link' in z:
        R=rot(z['bframe'][:-1].reshape(-1,4)).reshape(-1,6,3,3)
        for i,(idx,k) in enumerate(zip(meta['ids'],['root','left','right'])):
            F,M=[mv(tr(A)@R[:,idx],x) for x in np.split(z['link'][:,i],2,1)]
            arm=mv(tr(A),z['bpos'][:-1,idx]-z['bpos'][:-1,0])
            errors[k]=(b[:,2:8].sum(1) if not i else b[:,2-i])-np.c_[F,M+cross(arm,F)]
    r=r+mv(U,y['arm'][:-1,None])
    body=group(np.concatenate([f,cross(r,f)+c],2))
    world=np.concatenate([mv(A[:,None],x) for x in np.split(body,2,2)],2)
    errors['C']=world[:,:8].sum(1)-y['net']
    for name,e in errors.items():
        J,K=np.split(e,2,1)
        tables['validation'].append(dict(**key,item=name,F=peak(J),M=peak(K),
            J=peak(impulse(J)),K=peak(impulse(K)),absJ=peak(impulse(abs(J))),absK=peak(impulse(abs(K)))))
    flow=np.concatenate([stack('local_velocity_b'),stack('alpha_raw_rad')[...,None]*deg,
        stack('alpha_rad')[...,None]*deg,stack('dynamic_pressure_pa')[...,None]],2)
    return dict(A=A,r=r,f=f,c=c,b=body,w=world,flow=flow)

if __name__=='__main__':
    for k in ['F','R30']:
        z=dict(np.load(work/('D1t'+k+'.npz')))
        replay(z,evaluate(z,np.zeros(3)),dict(mode=k))
    print(pd.DataFrame(tables['validation']).to_string(index=False))
