"""Reconstruct stations from T03 pre-step poses. No second physics rollout."""
from t04_tables import *
from c1a_analyze import impulses
import torch
from flapping_bot.physics.control_aero_3d import ControlAero3DConfig,flat_plate_polar,added_mass_wrench,ULLTConfig
from flapping_bot.physics.control_aero_kinematics import LinkKinematics3D


def dot(x,y):
    return (x*y).sum(-1)


def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True)


def stations(z,i,n):
    ids=[4,2]
    def get(k): return torch.tensor(z[k][:n,i])
    R=torch.tensor(xyz(z['bframe'][:n,i,ids].reshape(-1,4)).as_matrix().reshape(n,2,3,3),dtype=torch.float32)
    com=get('bpos')[:,ids]
    origin=com-(R@torch.Tensor(REF['com'])[ids,:3,None]).squeeze(-1)
    ph=get('phase')
    g,m,rel=kin.sample(origin,R,com,get('bvel')[:,ids],get('bomega')[:,ids],get('wind'),ph,
                       get('frequency')*(2*torch.pi),get('twist'),get('joint_velocity')[:,[1,0]],
                       get('qdd')[:,None]*torch.tensor([-1,1]))
    w=m.flow_three_quarter_w_mps
    span=g.span_w
    alpha=torch.atan2(dot(w,g.normal_w),-dot(w,g.chord_forward_w))
    polar=flat_plate_polar(alpha,cfg.polar,baseline_cd=cfg.profile_cd)
    a=g.chord_m*g.width_m
    vs=dot(w,span)
    perp=w-vs[...,None]*span
    q=.5*cfg.rho*dot(perp,perp)*a
    drag=torch.nn.functional.normalize(perp,dim=-1)
    af,ac=added_mass_wrench(g,rel,ULLTConfig())
    terms=dict(KJ=(cfg.rho*get('gamma')*g.width_m)[...,None]*torch.linalg.cross(w+get('induced'),span),
               sep=(q*polar.separation_weight*(2*alpha).sin())[...,None]*torch.linalg.cross(span,drag),
               drag=(q*polar.cd)[...,None]*drag,skin=(.5*cfg.rho*cfg.span_friction_cd*a*vs.abs()*vs)[...,None]*span,AM=af)
    F=sum(terms.values())
    ref=get('bpos')[:,0,None]
    moment=torch.linalg.cross(g.quarter_chord_w_m-ref,F-af)+torch.linalg.cross(g.three_quarter_chord_w_m-ref,af)+ac
    W=get('parts')[:,:2].flip(1)
    B=torch.tensor(xyz(get('quat').numpy()).as_matrix(),dtype=torch.float32)
    actual=torch.cat([v.reshape(n,2,10,3).sum(2)@B for v in [F,moment]],2)
    error=(actual-W).abs().amax((0,1))
    assert error.max()<.003,error
    # Exact quarter-chord material velocity. Relative twist rotates about local -y.
    theta=[]; rates=[]
    for local in kin.local:
        radii=torch.cat([local.edge_start_w_m,local.edge_end_w_m],1)[...,1:].norm(dim=-1)
        s=local.quarter_chord_w_m[...,1:].norm(dim=-1)/radii.max()
        theta.append(35*(1.5*s-.5*s*s)*ph.cos()[:,None])
        rates.append(-np.radians(35)*(1.5*s-.5*s*s)*ph.sin()[:,None]*get('frequency')[:,None]*2*torch.pi)
    twist=torch.cat(theta,1)
    axis=-R[:,:,:,1].repeat_interleave(10,dim=1)
    arm=g.quarter_chord_w_m-origin.repeat_interleave(10,dim=1)
    vq=get('bvel')[:,ids].repeat_interleave(10,dim=1)+torch.linalg.cross(
        get('bomega')[:,ids].repeat_interleave(10,dim=1),g.quarter_chord_w_m-com.repeat_interleave(10,dim=1))
    vq+=torch.linalg.cross(axis*torch.cat(rates,1)[...,None],arm)
    power=dot(F-af,vq)-dot(af,w)+dot(ac,m.angular_velocity_w_rad_s)
    # Flow angle in link xz, positive air moving upward. Swept section alpha is separate.
    wr=w.reshape(n,2,10,3)@R
    inflow=torch.atan2(wr[...,2],-wr[...,0]).rad2deg().reshape(n,20)
    fields=dict(alpha=alpha.rad2deg(),twist=twist,inflow=inflow,power=power)
    for name,v in {**terms,'sum':F,'momentBase':moment}.items():
        for j,c in enumerate('xyz'): fields[name+c]=v[...,j]
    return {k:v.numpy() for k,v in fields.items()},error.numpy()


def analyze(name,i):
    edges=sections(z['phase'][:,i])[:4]
    n=int(np.ceil(edges[-1]))
    fields,error=stations(z,i,n)
    ledger=impulses(z,i,dict(case=name,goal=''),edges,root)
    y=state(z,i)
    B=xyz(z['quat'][:n,i]).as_matrix()
    v=y[:,23:26]
    t=unit(v[:n])
    side=unit(np.cross([0,0,1],t))
    track=np.stack([t,side,np.cross(t,side)],2)
    parts=z['parts'][:n,i].astype(float)
    f=parts[:,:,:3]@B.transpose(0,2,1)
    G=np.asarray(REF['gravity'])*M.sum()
    aero=f.sum(1)
    wing=f[:,:2].sum(1)
    vel=z['bvel'][:,i].astype(float)
    om=z['bomega'][:,i].astype(float)
    rot=xyz(z['bframe'][:,i].reshape(-1,4)).as_matrix().reshape(len(v),6,3,3)
    I=rot@np.array(REF['inertia']).reshape(-1,3,3)@rot.swapaxes(-1,-2)
    K=.5*(dot(vel,vel)@M+dot(om,(I@om[...,None])[...,0]).sum(1))
    mid=lambda x:(x[:n]+x[1:n+1])/2
    external=np.zeros(n)
    for j,k in enumerate(REF['ids']):
        L=z['link'][:n,i,j]
        for arr,vec in [(vel,L[:,:3]),(om,L[:,3:])]:
            external+=dot(mid(arr[:,k]),(rot[:n,k]@vec[...,None])[...,0])
    # Inverse dynamics at each child COM. Pair the joint wrench with its
    # opposite on the parent transported to that same point.
    spin=(I@om[...,None])[...,0]
    pos=z['bpos'][:,i].astype(float)
    joint=np.zeros((n,6))
    for k in range(1,6):
        force=M[k]*(480*np.diff(vel[:n+1,k],axis=0)-REF['gravity'])
        torque=480*np.diff(spin[:n+1,k],axis=0)
        if k in REF['ids']:
            load=z['link'][:n,i,REF['ids'].index(k)]
            force-=(rot[:n,k]@load[:,:3,None])[...,0]
            torque-=(rot[:n,k]@load[:,3:,None])[...,0]
        vrel=mid(vel[:,k]-vel[:,0])-np.cross(mid(om[:,0]),mid(pos[:,k]-pos[:,0]))
        joint[:,k]=dot(force,vrel)+dot(torque,mid(om[:,k]-om[:,0]))
    for idx,(a,b) in enumerate([*zip(edges,edges[1:]),(0,edges[-1])]):
        beat=['1','2','3','all'][idx]
        tag=dict(name=name,beat=beat)
        weight=np.clip(b-np.arange(n),0,1)-np.clip(a-np.arange(n),0,1)
        mean=lambda x:np.average(x,axis=0,weights=weight)
        dt=(b-a)/480
        delta=lambda x:point(x,b)-point(x,a)
        vm=mean(mid(v))
        p=mean(dot(aero,mid(v)))
        pg=G@vm
        dk=delta(.5*M.sum()*dot(v,v))
        row=dict(**tag,dt=dt,dK=dk,aeroW=p,gravityW=pg,workError=dk-(p+pg)*dt,rigidAeroW=mean(external),
                 localWingW=mean(fields['power'].sum(1)),driveResidualW=delta(K)/dt-pg-mean(external),
                 reconF=max(error[:3]),reconM=max(error[3:]),rootDz=delta(y[:,2]),baseDz=delta(z['root_com'][:,i,2]),
                 cmDz=delta(y[:,22]),dTAS=delta(y[:,15]),dCMspeed=delta(np.linalg.norm(v,axis=1)),
                 gamma=np.degrees(np.arcsin(unit(vm)[2])),afterTrack=mean(wing)@unit(vm),
                 afterBody=mean(wing)@Rotation.from_euler('xyz',average(y,a,b)[6:9],degrees=True).as_matrix()[:,0])
        row.update(wingDriveW=mean(joint[:,[2,4]].sum(1)),tailDriveW=mean(joint[:,[1,3,5]].sum(1)),
                   driveErrorW=row['driveResidualW']-mean(joint.sum(1)))
        for key in 'Px Py Pz Hx Hy Hz'.split():
            row[key+'Err']=sum(q['error_'+key] for q in (ledger[:3] if idx==3 else [ledger[idx]]))
        balances.append(row)
        for label,F in zip(['left','right','tail','body','wing','aero','net'],[*f.transpose(1,0,2),wing,aero,aero+G]):
            proj.append(dict(**tag,part=label,**dict(zip('X Y Z u v w T L N'.split(),
                     np.r_[mean(F),mean(np.einsum('ni,nij->nj',F,B)),mean(np.einsum('ni,nij->nj',F,track))]))))
        # All six body external resultants including individual weights, about G.
        positions=z['bpos'][:n,i].astype(float)
        center=np.average(positions,weights=M,axis=1)
        forces=np.broadcast_to(M[:,None]*REF['gravity'],positions.shape).copy()
        couples=np.zeros_like(forces)
        for j,k in enumerate(REF['ids']):
            wrench=z['link'][:n,i,j]
            forces[:,k]+=(rot[:n,k]@wrench[:,:3,None])[...,0]
            couples[:,k]=(rot[:n,k]@wrench[:,3:,None])[...,0]
        np.testing.assert_allclose(forces.sum(1),aero+G,atol=1e-5)
        couples+=np.cross(positions-center[:,None],forces)
        for k,label in enumerate(REF['body']):
            entry=dict(**tag,body=label)
            for prefix,U in [('F',forces[:,k]),('M',couples[:,k])]:
                for frame,A in [('world',np.eye(3)),('flu',B),('path',track)]:
                    for c,value in zip('xyz',mean(U@A if A.ndim==2 else np.einsum('ni,nij->nj',U,A))):
                        entry[prefix+frame+c]=value
            bodies.append(entry)
        for k,label in enumerate(['R','L']):
            for band,(l,h) in zip(['inner','mid','outer'],[(0,3),(3,7),(7,10)]):
                if k==0: l,h=10-h,10-l
                for up in [True,False]:
                    wt=weight*(z['joint_velocity'][:n,i,0]>0 if up else z['joint_velocity'][:n,i,0]<=0)
                    data={}
                    for key,x in fields.items():
                        angle=key in ['alpha','inflow','twist']
                        data[key]=wt@x[:,10*k+l:10*k+h].sum(1)/(wt.sum()*(h-l) if angle else weight.sum())
                    strips.append(dict(**tag,side=label,band=band,up=up,share=wt.sum()/weight.sum(),**data))


if __name__=='__main__':
    cfg=ControlAero3DConfig(backend='I3D',sections_per_wing=10,twist_amplitude_deg=35)
    kin=LinkKinematics3D(ROOT/'outputs_DeLaurier/right_wing_te_fit_poly5_gap50.csv',
                        ROOT/'source/isaaclab_assets/data/flapping_bot/robots/flap_robot_552/urdf/flap_robot_552.urdf',cfg)
    path=ROOT/'logs/t03_r01/check'
    z=dict(np.load(path/'main.npz'))
    names=list(pd.read_csv(path/'main.csv').name)
    bodies=[];balances=[];proj=[];strips=[]
    for name in 'natA hardobsA base8.7 base9.25 threeB hardobsB hardobs28 hardobs12 release'.split():
        analyze(name,names.index(name))
    save(bodies,'bodies')
    save(balances,'balance');save(proj,'projection');save(strips,'stations')
