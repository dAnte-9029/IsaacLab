import time
from collections import defaultdict
import torch
from plan import *
from c0_native import codec,mix

D=np.array([1,-1,-1])


def convert(q):
    return R.from_matrix(D[:,None]*R.from_quat(q).as_matrix()*D)


def body(x,wind,arm):
    rot=convert(x['q'])
    omega=rot.apply(x['w']*D)
    vel=(x['p']-wind)*D+np.cross(omega,rot.apply(arm))
    return np.r_[np.roll(rot.as_quat(),1),vel,omega]


def geometry():
    for j in range(3):
        for a in [0,.3]:
            q=R.from_rotvec(np.eye(3)[j]*a).as_quat()
            np.testing.assert_allclose(convert(q).as_rotvec(),D*np.eye(3)[j]*a,atol=1e-12)
            np.testing.assert_allclose(convert(convert(q).as_quat()).as_matrix(),R.from_quat(q).as_matrix())
    x=dict(q=[0,0,0,1],w=[0,0,1],p=np.zeros(3))
    np.testing.assert_allclose(body(x,0,[1,0,0])[4:7],[0,-1,0])
    for w in [np.zeros(3),np.array([2,-3,0])]:
        x['p']=np.array([8,2,1])
        y=body(x,w,[0,0,0])[4:7]
        np.testing.assert_allclose((y*D+w)*.5,x['p']*.5)


def decode(job,b,arm):
    i,day,k,rud,wind,tag=job
    x=data[i]
    if tag=='long': x=x['long']
    u=x['u']
    a,h=F.loc[day]
    ref=b.x[0,10:]
    sides=[ref[0]+ref[1],ref[0]-ref[1],ref[2]]
    raw=sides+(u[:,1:]-centers.get(day,np.zeros(3)))*[*K[k],rud]
    l,r,y=np.radians(raw).clip(*[v.numpy()[[1,2,0]] for v in b.sim.tail.values()]).T
    tape=np.c_[np.clip(a+h*u[:,0],0,5),(l+r)/2,(l-r)/2,y]
    phi=int(tag[-1])/4 if tag.startswith('phase') else x['late' if tag=='late' else 'phi']
    wind=x['wind'] if wind=='Wt' else np.zeros(3)
    return tape,x['seed'],phi,x['f'][0],body(x,wind,arm if tag!='COM' else arm*0),wind,raw


def execute(b,run,snap,inject,rootstate,stage):
    geometry()
    s=b.sim
    n=s.n
    arm=s.e._robot.data.body_com_pos_b[0,0].numpy().copy()
    groups=defaultdict(list)
    for job in jobs(stage):
        i,day,k,rud,wind,tag=job
        branches='4' if stage in ('fit','drive') else '0M' if k==0 else '0M4'
        groups[(branches,g.at[i,'family'],60 if tag=='long' else 30)].append(job)
    t=time.monotonic()
    print('PLAN',[(group,len(tasks)) for group,tasks in groups.items()],flush=True)
    for m,((branches,h,pre),tasks) in enumerate(groups.items()):
        for j in range(0,len(tasks),n):
            name=f'b{m}_{j}'
            batch=tasks[j:j+n]
            files=[s.out/(name+v+'.npz') for v in branches]
            if all(p.exists() for p in files):continue
            assert not any(p.exists() for p in files)
            padded=batch+[batch[-1]]*(n-len(batch))
            tape,seed,phi,f,rv,w,raw=map(np.stack,zip(*(decode(job,b,arm) for job in padded)))
            assert np.isfinite(np.c_[seed,phi,f,rv]).all() and max(seed)<=5
            u=np.swapaxes(tape,0,1).copy()
            encoded=torch.tensor(u,dtype=torch.float32)
            for tick in encoded:
                torch.testing.assert_close(codec(tick,s.freq,s.tail)[1],mix(tick),atol=1e-6,rtol=0)
            x=b.x.copy()
            x[:,9]=seed
            x[:,10:]=np.degrees(u[0,:,1:])
            s.init(x)
            warm=run(u[:pre])
            root=rootstate()
            root[:,:3]=s.e._spawn_root_state[:,:3].numpy()
            root[:,3:]=rv
            inject(root,phi,f)
            path=snap(name+'start')
            future=u[pre:]
            # Idle slots receive the same constant target on every restore.
            future[:,len(batch):]=future[:1,len(batch):].copy()
            np.savez(s.out/(name+'meta'),batch=batch,w=w,raw=raw,tape=tape,preflags=warm['flags'],phi=phi)
            prev=None
            for branch,file in zip(branches,files):
                s.restore(path)
                a=future.copy()
                if branch=='0':a[:]=a[0].copy()
                if branch=='M':a[:,:,1:]=a[0,:,1:].copy()
                if stage=='drive':
                    from posthoc import measured
                    measured(padded)
                z=run(a)
                v=np.where(np.array([job[-1]=='COM' for job in padded])[:,None],z['velocity'][0],z['link_velocity'][0])
                np.testing.assert_allclose(v*D+w,np.stack([data[job[0]]['p'] for job in padded]),atol=3e-6)
                if prev is not None:
                    for slot in range(n):
                        diff=np.flatnonzero((prev[0][:,slot]!=a[:,slot]).any(1))
                        ix=int(diff[0])*8 if len(diff) else len(a)*8
                        for key in ['joint','velocity','omega','quat','history','phase','governed']:
                            np.testing.assert_array_equal(prev[1][key][:ix+1,slot],z[key][:ix+1,slot])
                prev=a,z
                size=len(batch)
                np.savez(file,**{k:v[:,:size] for k,v in z.items()})
                print(name,branch,size,'s',round(time.monotonic()-t,2),'flags',z['flags'][:,:size].sum((0,1)),flush=True)
