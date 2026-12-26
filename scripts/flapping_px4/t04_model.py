"""T04 CPU native diagnostic batches only."""
from t03_model import bases, output, Plant, torch, pd
from c1a_math import *


def pulse(sim):
    """Run all branches from phase zero with identical pre-pulse commands."""
    X=[]; starts=[]; du=[]
    for x,it in bases.values():
        for j in range(4):
            for k in range(13):
                X.append(x)
                starts.append(round(15*j/x[9]))
                a=np.zeros(4)
                if k in range(1,9):
                    a[(k-1)//2]=1 if k%2 else -1
                if k>=9:
                    a[:2]=[1 if k<11 else -1,1 if k%2 else -1]
                du.append(a*[.1,*np.radians([1,1,1])])
    sim.init(np.array(X))
    starts=np.array(starts)
    rows=[sim.state()]
    loads=[]
    for t in range(max(starts)+72):
        u=sim.u+torch.tensor(np.array(du)*((t>=starts)&(t<starts+12))[:,None],dtype=torch.float32)
        for l,s in sim._interval(u):
            rows.append(s)
            loads.append(l)
    np.savez(sim.out/'flight',starts=starts,**{k:np.stack([r[k] for r in data]) for data in (rows,loads) for k in data[0]})


def run(mode,out):
    torch.set_num_threads(1)
    if mode=='pulse':
        sim=Plant(out,104)
        pulse(sim)
    else:
        sim=shoot(mode,out)
    sim.e.close()


def reaction(sim):
    from isaaclab.utils.math import matrix_from_quat
    robot=sim.e._robot
    write=robot.set_external_force_and_torque
    sim.errors=torch.zeros(2)

    def add(**kw):
        # Equivalent force at G translated to base COM, plus FRD pitch couple.
        d=robot.data
        R=matrix_from_quat(d.root_quat_w)
        p=d.body_com_pos_w
        arm=((p-p[:,sim.ids[:1]])*sim.mass[:,:,None]).sum(1)/sim.mass.sum(1)[:,None]
        fx,fz,my=sim.ext.T
        zero=torch.zeros_like(fx)
        F=torch.stack([fx,zero,fz],1)
        M=torch.stack([zero,-my,zero],1)
        tau=torch.linalg.cross(arm,F)
        for field,w in [('forces',F),('torques',tau)]:
            v=kw[field].clone()
            v[:,0]+=(R.transpose(1,2)@w[:,:,None]).squeeze(2)
            if field=='torques': v[:,0]+=M
            change=(R@(v[:,0]-kw[field][:,0])[:,:,None]).squeeze(2)
            if field=='forces':
                actual=change
                sim.errors[0]=max(sim.errors[0],(actual-F).abs().max())
            else:
                err=change-torch.linalg.cross(arm,actual)-(R@M[:,:,None]).squeeze(2)
                sim.errors[1]=max(sim.errors[1],err.abs().max())
            kw[field]=v
        return write(**kw)
    robot.set_external_force_and_torque=add


def shoot(mode,out):
    """Continue pitch in four steps, then refine all three cycles in parallel.

    The 13 columns are the nine root states, differential, Fx, Fz and
    either common or a pitch couple. A3 free trims have 12 columns.
    Slot 0 per job is the nominal trajectory. The remaining slots give
    forward differences, with one unused padding slot for free trims.
    """
    ref=pd.read_csv(C0.parent/'2026-12-26-t03/check.csv').set_index('name')
    jobs=[]
    for key,goal in zip(['base8.7','base9.25','natA','threeB','three28'],['','','A','B','28']):
        row=ref.loc[key]
        for fixed in [False,True]:
            for label in (['origin','high','other','seed'] if goal=='A' else ['high'] if goal else ['origin']):
                x=np.r_[row[KEYS].values.astype(float),0.,0.,0.]
                if label=='other': x[12]=bases[8.7][0][12]
                if label=='seed': x[3]+=.25
                target=row.theta1 if label=='origin' else ref.loc['hardobs'+goal,'T']
                ids=[*range(9),11,13,14,15 if fixed else 10]
                jobs.append((key+'_'+label+('_M' if fixed else '_S'),row.V,row.theta1,target,x,ids))
    if mode=='variant':
        jobs=variants(jobs,out)
    n=len(jobs)
    sim=Plant(out,14*n)
    reaction(sim)
    if mode=='variant': install(sim,jobs)
    sim.fast=True
    X=np.stack([j[4] for j in jobs])
    scale=np.r_[SCALE,1,3,.05]
    h=np.r_[FD,.02,.05,.002]
    trace=[]
    for it in (range(3,9) if mode=='variant' else range(9)):
        batch=np.vstack([np.vstack([x,x+np.diag(h)[np.resize(ids,13)]]) for x,(*_,ids) in zip(X,jobs)])
        sim.ext=torch.tensor(batch[:,13:],dtype=torch.float32)
        sim.init(batch[:,:13])
        count=1 if it<7 else 3
        z=sim.advance(18 if count==1 else 52)
        for i,(name,V,t0,T,x0,ids) in enumerate(jobs):
            x=X[i]
            def residual(k):
                a=output(z,k,V,count)
                a[-count:]=(a[-count:]-T)/.03
                return a
            y=np.array([residual(k) for k in range(i*14,i*14+14)])
            if name.endswith('trim'): y=y[:,:-count]
            J=((y[1:1+len(ids)]-y[0])* (scale[ids]/h[ids])[:,None]).T
            b=y[0].copy()
            fraction=min(1,(it+1)/(2 if 'seed' in name else 4))
            if not name.endswith('trim'): b[-count:]+=(1-fraction)*(T-t0)/.03
            for a in [b,J]:
                a[np.arange(count)*12+11]*=10
                a[np.arange(count)*12+10]*=3
            trace.append(dict(name=name,it=it,V=V,T=T,rank=np.linalg.matrix_rank(J),cond=np.linalg.cond(J),
                              peak=max(abs(y[0])),**dict(zip(KEYS+['Fx','Fz','My'],x))))
            step=np.linalg.lstsq(J,-b,rcond=1e-7)[0]
            x[ids]+=scale[ids]*step
            x[:13]=np.clip(x[:13],LO,HI)
        pd.DataFrame(trace).to_csv(out/'trace.csv',index=False)
        print(it,max(r['peak'] for r in trace[-n:]),flush=True)
    df=pd.DataFrame(trace).query('it>=7').sort_values('peak').drop_duplicates('name')
    df.to_csv(out/'solutions.csv',index=False)
    if mode=='variant': sim.labels=np.resize(df.name.str.split('_').str[0].values,sim.n)
    sim.fast=False
    sim.full=True
    xx=np.resize(df[KEYS].values,(sim.n,13))
    sim.ext=torch.zeros((sim.n,3))
    sim.ext[:n]=torch.tensor(df[['Fx','Fz','My']].values)
    sim.init(xx)
    sim.advance(52,'check')
    np.savetxt(out/'errors',sim.errors.numpy())
    return sim


def variants(jobs,out):
    """Use accepted T04 reactions as seeds. No changes outside the variant process."""
    checked=pd.read_csv(C0.parent/'2026-12-26-t04/shoot.csv').set_index('name')
    assert checked.loc[checked.index.str.startswith(('natA','base')),'passed'].all()
    result=[]
    for label in ['i+','i-','t+','t-']:
        for name,V,t0,T,x,ids in jobs:
            if not name.startswith(('base8.7_origin','natA_high')): continue
            row=checked.loc[name]
            seed=row[KEYS+['Fx','Fz','My']].values.astype(float)
            result.append((label+'_'+name,V,T,T,seed,ids))
        result.append((label+'_trim',8.7,0,0,np.r_[bases[8.7][0],0,0,0],list(range(12))))
    return result


def install(sim,jobs):
    """Split only the twist evaluator. Geometry, derivatives and AM share the same jets."""
    from dataclasses import replace
    from flapping_bot.physics import control_aero_kinematics as kin
    original=kin.twist_wing
    sim.labels=np.repeat([job[0].split('_')[0] for job in jobs],14)

    def vary(local,zero,phase,rate,alpha,cfg):
        blocks=[]; order=[]
        for label in np.unique(sim.labels):
            j=np.flatnonzero(sim.labels==label)
            order.extend(j)
            sign=1 if label[1]=='+' else -1
            change=dict(amplitude_deg=35+sign*2) if label[0]=='t' else dict(theta0_root_deg=sign,theta0_tip_deg=sign)
            blocks.append(original(local,zero,phase[j],rate[j],alpha[j],replace(cfg,**change)))
        inv=np.argsort(order)
        def join(items):
            return type(items[0])(*(torch.cat([getattr(a,key) for a in items])[inv] for key in vars(items[0])))
        return tuple(join(items) for items in zip(*blocks))
    kin.twist_wing=vary
