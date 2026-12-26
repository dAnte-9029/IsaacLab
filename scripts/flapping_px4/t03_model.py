"""One-cycle constrained shooting. All final checks run on independent continuous trajectories."""
from c1a_math import *
import pandas as pd
from scipy.optimize import minimize
import torch
from c1a_native import Plant

T02=C0.parent/'2026-12-26-t02'
bases={}
for g in [8.7,9.25]:
    a=json.loads((C0.parent/f'2026-12-22-c1a/{g}.json').read_text())
    bases[g]=np.array(a['x']),a['it']


def measure(z,i,g):
    b=sections(z['phase'][:,i])[1]
    v=values(z,i)
    body=xyz(z['quat'][:,i]).inv().apply(v[:,:3])
    beta=np.degrees(np.arcsin(body[:,1]/v[:,-1]))
    return np.r_[residuals(z,i,g,1)[0]/LIMIT,average(np.c_[-v[:,4],beta],0,b)]


def jac(y):
    return ((y[1:14]-y[14:27])*SCALE[:,None]/(1.4*FD[:,None])).T


def cases():
    for g,theta in [(8.7,7.6336),(9.25,6.7498)]:
        x=bases[g][0]
        yield f'base{g}',g,g,None,None,None
        for r in [-12,-7,-2,-1,1,2,7,12]:
            yield f'r{g}_{r}',g,g,None,None,x[-1]+r if abs(r)<=2 else r
        for d in [-2,2,4,6]:
            yield f'p{g}_{d}',g,g,None,theta+d,None
        if g==8.7:
            for d in [2,4,6]:
                yield f'fix{d}',g,g,x[9],theta+d,None
    for row in pd.read_csv(T02/'level.csv').itertuples():
        for target in [None,row.pitch]:
            yield ('nat' if target is None else 'obs')+row.block,8.7,row.grid,row.hz,target,None
    for name,g,v,f,t,r in extra():
        yield name,g,v,f,t,r


def extra():
    yield 'altA',8.7,8.710124,3.601909,10.15168,None
    yield 'alt4',8.7,8.7,None,11.6336,None


def correct(x,y,J,f,t,r):
    # Linearized equality for the beat mean. Eliminate fixed controls.
    lo,hi=(LO-x)/SCALE,(HI-x)/SCALE
    if f is not None:
        lo[9]=hi[9]=0
    if r is not None:
        lo[-1]=hi[-1]=0
    A,b=J[:12],y[:12]
    cons=[] if t is None else [dict(type='eq',fun=lambda d:J[12]@d+y[12]-t,jac=lambda d:J[12])]
    opt=minimize(lambda d:np.sum((A@d+b)**2)/1e4,np.zeros(13),
                 jac=lambda d:2*A.T@(A@d+b)/1e4,bounds=list(zip(lo,hi)),
                 constraints=cons,method='SLSQP',options=dict(ftol=1e-13,maxiter=180))
    return np.clip(x+SCALE*opt.x,LO,HI),opt.success


def solve(sim):
    sim.fast=True
    jobs=list(cases())
    X=[]; Js=[]; spec=[]
    for g,(x,it) in bases.items():
        z=dict(np.load(ROOT/f'logs/c1a_1222/opt/fit_{g}_{it:02}.npz'))
        y=np.array([measure(z,i,g) for i in range(29)])
        J=jac(y)
        _,s,v=np.linalg.svd(J[:12])
        n=v[-1]*np.sign(v[-1,-1])
        spec.append(dict(g=g,noise=max(abs(y[-1]-y[0])),**dict(zip(KEYS,n*SCALE)),
                         theta=J[12]@n,beta=J[13]@n,**{f's{i}':u for i,u in enumerate(s)}))
        for name,base,V,f,t,r in jobs:
            if base!=g: continue
            xx=x.copy()
            if r is not None: xx+=n*SCALE*(r-x[-1])/n[-1]
            if f is not None: xx[9]=f
            if name.startswith('alt'): xx+=n*SCALE*8
            if f is not None: xx[9]=f
            xx=np.clip(xx,LO,HI)
            X.append(xx);Js.append(J.copy())
    pd.DataFrame(spec).to_csv(sim.out/'sv.csv',index=False)
    jobs.sort(key=lambda row:row[1])
    rows=[]
    for it in range(10):
        sim.init(np.array(X))
        z=sim.advance(int(np.ceil(61/min(x[9] for x in X))),f'iter{it}')
        Y=[]
        for i,((name,g,V,f,t,r),x,J) in enumerate(zip(jobs,X,Js)):
            y=measure(z,i,V)
            Y.append(y)
            if it:
                d=(x-last[i])/SCALE
                if np.linalg.norm(d)>.025:
                    J+=np.outer(y-prev[i]-J@d,d)/(d@d)
            new,ok=correct(x,y,J,f,t,r)
            mat=J[:12+(t is not None),[k for k in range(13) if not (k==9 and f is not None or k==12 and r is not None)]]
            rows.append(dict(name=name,V=V,F=f,T=t,R=r,it=it,ok=ok,cond=np.linalg.cond(mat),
                             **dict(zip(KEYS,x)),theta=y[12],beta=y[13],norm=np.linalg.norm(y[:12]),
                             peak=max(abs(y[:12])),err=0 if t is None else y[12]-t))
            X[i]=x if name.startswith('base') else new
        last=[np.array(list(row[k] for k in KEYS)) for row in rows[-len(X):]]
        prev=Y
        pd.DataFrame(rows).to_csv(sim.out/'steps.csv',index=False)


def run(mode,out):
    torch.set_num_threads(1)
    n=len(selection(out.parent)) if mode=="check" else {"drive":2,"solve":len(list(cases())),"edge":len(edges()),"wave":108}[mode]
    sim=Plant(out,n)
    if mode=="drive":
        drive(sim)
    elif mode=="solve":
        solve(sim)
    elif mode=="edge":
        edge(sim)
    elif mode=="check":
        check(sim)
    else:
        wave(sim)
    sim.e.close()


def drive(sim):
    from t02_data import lock,read
    _,dev=lock()
    ids=[k for k,d in dev.items() if d['flight_date']=='2026-09-13'
         and {98734722,104517960}<=set(read(k,'h')['h'].timestamp_us)]
    assert len(ids)==1
    m=read(ids[0],'m')['m']
    t=m.timestamp_us.to_numpy()
    assert np.all(np.diff(t)>=0)
    clock=98734722+np.arange(348)*1e6/60
    j=t.searchsorted(clock,'right')-1
    assert j.min()>=0 and (clock-t[j]).max()<100000
    fold=pd.read_csv(T02/'folds.csv').set_index('day').loc['2026-09-13']
    targets=np.clip(fold.a+fold.b*m['control[0]'].values[j],0,5)
    sim.full=True
    sim.init(bases[8.7][0])
    states=[sim.state()]
    loads=[]
    for f in targets:
        u=sim.u.clone()
        u[1,0]=float(f)
        for l,s in sim._interval(u):
            loads.append(l)
            states.append(s)
    z={k:np.stack([row[k] for row in data]) for data in (states,loads) for k in data[0]}
    np.savez(sim.out/'pair.npz',**z,age_us=clock-t[j],static=targets)


def edges():
    jobs=[]
    for g,theta in [(8.7,7.6336),(9.25,6.7498)]:
        for d in [-.16,-.08,.08,.16,.24]:
            jobs.append((f'e{g}_{d}',g,g,None,theta+d))
    for name,g,V,f,t,r in cases():
        if name.startswith('nat'):
            jobs.append(('three'+name[3:],g,V,f,None))
        if name in ['obsA','obsB','p8.7_2','obs28','obs12']:
            jobs.append(('hard'+name,g,V,f,t))
    for d in [-.16,-.08,.08,.16]:
        jobs.append((f'fixed{d}',8.7,8.7,bases[8.7][0][9],7.6336+d))
    jobs.append(('otherA',8.7,8.710124,3.601909,None))
    return jobs


def output(z,i,V,n):
    s=sections(z['phase'][:,i])
    v=values(z,i)
    return np.r_[(residuals(z,i,V,n)/LIMIT).flatten(),
                 [-average(v,a,b)[4] for a,b in zip(s[:n],s[1:])]]


def edge(sim):
    sim.fast=True
    jobs=edges()
    J0={}
    for g,(x,it) in bases.items():
        z=dict(np.load(ROOT/f'logs/c1a_1222/opt/fit_{g}_{it:02}.npz'))
        for n in [1,3]:
            J0[g,n]=jac(np.array([output(z,i,g,n) for i in range(27)]))
    X=[]; Js=[]; rows=[]
    for name,g,V,f,t in jobs:
        x=bases[g][0].copy()
        if f: x[9]=f
        if name=='otherA': x[-1]=4
        X.append(x)
        Js.append(J0[g,1 if name.startswith('hard') else 3].copy())
    for it in range(7):
        sim.init(np.array(X))
        z=sim.advance(int(np.ceil(182/min(x[9] for x in X))))
        Y=[]; new=[]
        for i,((name,g,V,f,t),x,J) in enumerate(zip(jobs,X,Js)):
            hard=name.startswith('hard')
            n=1 if hard else 3
            y=output(z,i,V,n)
            Y.append(y)
            if it:
                d=(x-last[i])/SCALE
                if np.linalg.norm(d)>.02:
                    J+=np.outer(y-prev[i]-J@d,d)/(d@d)
            lo,hi=(LO-x)/SCALE,(HI-x)/SCALE
            if f: lo[9]=hi[9]=0
            A,b=J[:-n],y[:-n]
            cons=[]
            if t:
                cons.append(dict(type='eq',fun=lambda d:J[-n]@d+y[-n]-t,jac=lambda d:J[-n]))
            if hard:
                cons.append(dict(type='eq',fun=lambda d:J[11]@d+y[11],jac=lambda d:J[11]))
            opt=minimize(lambda d:np.sum((A@d+b)**2)/1e4,np.zeros(13),
                         jac=lambda d:2*A.T@(A@d+b)/1e4,bounds=list(zip(lo,hi)),
                         constraints=cons,method='SLSQP',options=dict(ftol=1e-13,maxiter=180))
            new.append(np.clip(x+SCALE*opt.x,LO,HI))
            rows.append(dict(name=name,V=V,F=f,T=t,it=it,ok=opt.success,
                             cond=np.linalg.cond(np.delete(A,9,axis=1) if f else A),
                             **dict(zip(KEYS,x)),theta=y[-n],norm=np.linalg.norm(b),
                             peak=max(abs(b)),err=0 if not t else y[-n]-t,taserr=y[11]*LIMIT[11]))
        last,X,prev=X,new,Y
        pd.DataFrame(rows).to_csv(sim.out/'steps.csv',index=False)


def selection(root):
    frames=[]
    for stage in ['solve','edge']:
        assert (root/stage/'DONE').exists()
        df=pd.read_csv(root/stage/'steps.csv')
        # Among converged mean constraints select minimum scaled L2.
        df['miss']=np.maximum(0,df.err.abs()-.01)
        df['stage']=stage
        frames.append(df.sort_values(['miss','norm']).drop_duplicates('name'))
    df=pd.concat(frames).set_index('name')
    df.loc['release']=df.loc['base8.7']
    df.loc['release','pitch']-=2.51808
    df.loc['release','stage']='release'
    return df


def check(sim):
    df=selection(sim.out.parent)
    # Small offsets at the individual fixed frequencies. Keep rudder
    # fixed at the natural candidate or move inward from its bound.
    sim.fast=True
    g=8.7
    z=dict(np.load(ROOT/'logs/c1a_1222/opt/fit_8.7_06.npz'))
    J=jac(np.array([output(z,i,g,3) for i in range(27)]))
    extra={}
    for block in ['A','B','middle','28']:
        row=df.loc['three'+block]
        for offset in [-.16,-.08,.08,.16]:
            label=f'band{block}_{offset}'
            extra[label]=row.copy()
            extra[label]['T']=row.theta+offset
            extra[label]['stage']='band'
    band=pd.DataFrame(extra).T
    for it in range(3):
        xx=band[KEYS].to_numpy(float)
        sim.init(np.resize(xx,(sim.n,13)))
        z=sim.advance(52)
        for i,(name,row) in enumerate(band.iterrows()):
            x=xx[i]
            y=output(z,i,row.V,3)
            A,b=J[:-3],y[:-3]
            lo,hi=(LO-x)/SCALE,(HI-x)/SCALE
            lo[9]=hi[9]=0
            lo[-1],hi[-1]=max(lo[-1],-1),min(hi[-1],1)
            cons=[dict(type='eq',fun=lambda d:J[-3]@d+y[-3]-row['T'],jac=lambda d:J[-3])]
            opt=minimize(lambda d:np.sum((A@d+b)**2)/1e4,np.zeros(13),
                         jac=lambda d:2*A.T@(A@d+b)/1e4,bounds=list(zip(lo,hi)),
                         constraints=cons,method='SLSQP',options=dict(ftol=1e-13,maxiter=180))
            band.loc[name,KEYS]=np.clip(x+SCALE*opt.x,LO,HI)
            band.loc[name,'ok']=opt.success
            band.loc[name,'cond']=np.linalg.cond(np.delete(A,9,axis=1))
    # Separate final batch for these candidates, padded with nominal states.
    for tag,frame,count in [('band',band,52),('main',df,115)]:
        sim.fast=False
        sim.full=True
        frame[['V','F','T','stage','cond','ok']+KEYS].to_csv(sim.out/(tag+'.csv'),index_label='name')
        xx=frame[KEYS].to_numpy(float)
        sim.init(np.vstack([xx,np.tile(bases[8.7][0],(sim.n-len(xx),1))]))
        sim.advance(count,tag)


def stroke(phi,rate,alpha,amp):
    k=.5775
    a=k*phi.sin()
    b=k*phi.cos()
    den=1+a.square()
    c=amp/np.arctan(k)
    return c*a.atan(),c*b/den*rate,c*(b/den*alpha-a/den*(1+2*b.square()/den)*rate.square())


def wave(sim):
    # Only this process uses the alternative reference. Native joints,
    # measured-link aerodynamics and analytic accelerations share it.
    from flapping_bot.physics import ideal_inverse_dynamics_phase_drive as drive_module
    from flapping_bot.physics.sinusoidal_phase_drive import OpposedWingKinematics
    e=sim.e
    assert (sim.out.parent/'tables/check.csv').exists()
    amp=torch.full((sim.n,),float(e._wing_amp))
    amp[54:]=np.arctan(.5775)
    def candidate(*,phase_rad,phase_rate_rad_s,phase_acceleration_rad_s2,amplitude_rad,
                  left_joint_mid_rad,right_joint_mid_rad):
        q,v,a=stroke(phase_rad,phase_rate_rad_s,phase_acceleration_rad_s2,amp)
        return OpposedWingKinematics(q,v,a,left_joint_mid_rad+q,right_joint_mid_rad-q,v,-v,a,-a)
    drive_module.compute_opposed_wing_kinematics=candidate
    def initialize(X):
        sim.init(X)
        assert not e._phase.any()
        v=amp*(.5775/np.arctan(.5775))*2*np.pi*e._freq
        d=e._robot.data
        jv=d.joint_vel.clone()
        jv[:,e._joint_ids[0]]=v
        jv[:,e._joint_ids[1]]=-v
        e._robot.write_joint_state_to_sim(d.joint_pos.clone(),jv)
        e._native_holonomic.set_targets(e._native_holonomic_joint_paths,
                                        [float(e._wing_mid_L)]*sim.n,v.tolist())
        e.scene.write_data_to_sim()
        e.scene.update(dt=sim.dt)
    jobs=[('equal',8.7),('equal',9.25),('full',8.7),('full',9.25)]
    X=[bases[g][0].copy() for _,g in jobs]
    best=[np.inf]*4
    result=[None]*4
    sim.fast=True
    for it in range(6):
        batch=np.vstack([np.vstack([x,x+np.diag(.7*FD),x-np.diag(.7*FD)]) for x in X])
        initialize(batch)
        count=1 if it<2 else 3
        z=sim.advance(int(np.ceil((count+.02)*60/batch[:,9].min())))
        for i,(label,g) in enumerate(jobs):
            y=np.array([(residuals(z,j,g,count)/LIMIT).flatten() for j in range(27*i,27*i+27)])
            J=jac(y)
            x=X[i]
            print(it,label,g,max(abs(y[0])),flush=True)
            if count==3 and max(abs(y[0]))<best[i]:
                best[i]=max(abs(y[0]))
                result[i]=x,np.linalg.cond(J)
            A=np.zeros((2,13))
            A[0,3]=1
            A[1,5]=.16
            step=np.linalg.lstsq(np.vstack([J,A,.018*np.eye(13)]),
                                 -np.r_[y[0],x[3]*.5,x[5]*.08,np.zeros(13)],rcond=1e-7)[0]
            X[i]=np.clip(x+SCALE*step/max(1,max(abs(step))/2.5),LO+FD,HI-FD)
    rows=[];batch=[]
    for (label,g),(x,cond) in zip(jobs,result):
        for kind,xx in [('input',bases[g][0]),('trim',x)]:
            rows.append(dict(name=label+kind+str(g),V=g,F=None,T=None,stage='wave',
                             cond=cond if kind=='trim' else None,ok=True,**dict(zip(KEYS,xx))))
            batch.append(xx)
    # Pack equal and full candidates into adjacent groups of four.
    amp[4:]=np.arctan(.5775)
    sim.fast=False
    sim.full=True
    initialize(np.resize(batch,(sim.n,13)))
    pd.DataFrame(rows).to_csv(sim.out/'wave.csv',index=False)
    sim.advance(58,'wave')
