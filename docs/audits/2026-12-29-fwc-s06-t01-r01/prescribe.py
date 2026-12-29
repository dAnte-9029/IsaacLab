"""Drive only B via a six-component external wrench, never reset in-flight."""
from mechanics import *
from scipy.interpolate import interp1d

def sample(t,y,clock):
    ts = np.r_[0,clock[(clock>0)&(clock<=t[-1])]]
    obs = interp1d(t,y,axis=0)(ts)
    return interp1d(ts,obs,axis=0,bounds_error=False,fill_value=obs[-1])(t),ts[-1]

def bridge(t,target,initial):
    a = np.clip(t/.02,0,1)
    return target+(1-a**3*(10-15*a+6*a*a))[:,None]*(initial-target[0])

def path(A0,v,w):
    """BDF2 in R3 and normalized implicit quaternion update, BE startup."""
    x = np.zeros_like(v)
    q = np.empty((len(v),4))
    q[0] = Rotation.from_matrix(A0).as_quat()
    for k in range(1,len(v)):
        h = dt if k==1 else 2*dt/3
        def prev(y):
            return y[0] if k==1 else (4*y[k-1]-y[k-2])/3
        x[k] = prev(x)+h*v[k]
        p = prev(q)
        b = w[k]*h/2
        z = p+np.r_[p[3]*b+cross(p[:3],b),-p[:3]@b]
        q[k] = z/np.linalg.norm(z)
    return x,Rotation.from_quat(q).as_matrix()

def inputs(label):
    f,o = [dict(np.load(work/(label+k+'.npz'))) for k in 'FD']
    t = o['t']
    v,w = f['link_velocity'],f['omega']
    vs,endv = sample(t,v,o['ptime'])
    ws,endw = sample(t,w,o['wtime'])
    ang,enda = sample(t,f['euler'],o['qtime'])
    vr = bridge(t,(o['v']-o['wind'])*sign,v[0])
    wr = bridge(t,o['w']*sign,w[0])
    return o,f,np.stack([np.c_[v,w],np.c_[vr,wr],np.c_[vs,ws]]),ang,min(endv,endw,enda)

def load_snapshot(s,o):
    j = int(o['slot'])
    with np.load(str(o['prefix'])+'start.npz') as z:
        row = {k:z[k][j].copy() for k in z.files if z[k].ndim}
        for key in ['steps','common']:
            assert not s.get(key,[]) or s[key][0]==z[key]
            row[key] = z[key]
    folder = Path(str(o['prefix'])).parent
    origins = json.loads((folder/'plant.json').read_text())['origins']
    row['root'][:3] -= origins[j]
    for k,x in row.items():
        s.setdefault(k,[]).extend([x]*3)

def inverse(state,goal,target,total,correction,pilot=False):
    """One-step inverse impulse with lagged prediction-error correction.

    Wing velocity is predicted from the current native constraint row only.
    All actual joint updates, including servos, are left to PhysX.
    """
    A = rot(state['quat'])
    v,w,j,d = (state[k].astype(float) for k in ['link_velocity','omega','joint','joint_velocity'])
    y = book(*fk(A,v,w,j,d),A)
    u,r = np.split(goal,2,axis=1)
    B = A@Rotation.from_rotvec(dt*r).as_matrix()
    nxt = d.copy()
    nxt[:,:2] = (target[:,1]+.25*(target[:,0]-j[:,0])/dt)[:,None]*[1,-1]
    joint = j.copy()
    joint[:,:2] += (dt*target[:,1]+.6*(target[:,0]-j[:,0]))[:,None]*[1,-1]
    z = book(*fk(B,u,r,joint,nxt),B)
    expected = np.c_[z['P'],z['H']]
    current = np.c_[y['P'],y['H']]
    # Pilot used positive feedback. Preserve those two already spent cases.
    adjustment = 0 if correction is None else (current-correction)*(1 if pilot else -1)
    dP,dH = np.split((expected+adjustment-current)/dt,2,axis=1)
    f = mv(tr(A),dP-m*np.array(meta['gravity']))
    torque = mv(tr(A),dH-cross(mv(A,com[0])-y['C'],mv(A,f)))
    return np.c_[f,torque]-total,expected+adjustment

def run(s,out):
    if out.name=="rest" and not (work/"pilot"/"finished").exists():
        raise RuntimeError("missing pilot")
    import torch
    pilot = out.name=='pilot'
    labels = [f'D{i}{w}' for i in range(1,7) for w in 'tb' if ((i<=2 and w=='t')==pilot)]
    assert not (out/'started').exists()
    info = [inputs(l) for l in labels]
    goals = np.concatenate([d[2] for d in info],0)
    snapshots = {}
    for o,*_ in info:
        load_snapshot(snapshots,o)
    e = s.e
    robot = e._robot
    snap = {k:np.stack(v) if k not in ('steps','common') else v[0] for k,v in snapshots.items()}
    origins = e.scene.env_origins.numpy()
    snap['root'][:,:3] += origins
    file = out/'start.npz'
    np.savez(file,**snap)
    s.full = True
    s.restore(file)
    cmds = np.stack([row[0]['tape'][30:] for row in info],1).repeat(3,axis=1)
    states = [s.state()]
    loads = []
    predicted = None
    def control(u,a,decoded,alpha):
        nonlocal predicted
        cond = torch.stack([e._q_cmd,e._qd_cmd],1).numpy().copy()
        total = torch.cat([e._debug_last_force_b,e._debug_last_torque_b],1).numpy().copy()
        tail = torch.cat([e._debug_last_tail_force_b,e._debug_last_tail_moment_b_about_base_com_nm],1).numpy().copy()
        wrench,predicted = inverse(states[-1],goals[:,len(loads)+1],cond,total,predicted,pilot)
        raw = s.link.numpy().copy()
        assert s.ids[0]==0
        for block,delta in zip((robot._external_force_b,robot._external_torque_b),np.split(wrench,2,1)):
            block[:,0] += torch.tensor(delta,dtype=block.dtype)
        applied = torch.cat((robot._external_force_b[:,0],robot._external_torque_b[:,0]),1).numpy()-raw[:,0]
        return dict(total=total,tail=tail,support=applied,link=raw,constraint=cond,decoded=decoded.numpy().copy())
    s.loads = control
    (out/'started').touch(exist_ok=False)
    for tick,cmd in enumerate(cmds,1):
        s.u = torch.tensor(cmd,dtype=torch.float32)
        for load,state in s._interval(s.u):
            loads.append(load)
            states.append(state)
        if tick not in (6,30): continue
        passed = True
        for j,label in enumerate(labels):
            o,f,_,ang,end = info[j]
            for h,mode in enumerate('NRS'):
                slot = 3*j+h
                z = {k:np.stack([row[k][slot] for row in seq]).astype(float)
                     for seq in [states,loads] for k in seq[0]}
                z['bpos'] -= origins[slot]
                z.update(goal=goals[slot,:len(states)],sample_angle=ang,end=end)
                np.savez(work/(label+mode+str(tick)+'.npz'),**z)
                y = evaluate(z,o['wind'])
                F,T = [mv(y['A'][:-1],k) for k in np.split(z['support'],2,1)]
                J,K = impulse(F),impulse(T+cross(y['arm'][:-1],F))
                peak = lambda v:abs(v).max()
                err = [peak(z['link_velocity']-z['goal'][:,:3]),peak(z['omega']-z['goal'][:,3:]),
                       peak(y['eP']-J),peak(y['eH']-K)]
                tol = [.03,.03,.01,.002]
                if h==0:
                    err.extend([peak(J),peak(K)]+[peak(z[k]-f[k][:len(states)]) for k in ['joint','joint_velocity']])
                    tol.extend([.01,.002,.001,.05])
                ok = np.all(np.array(err)<tol) and not z['flags'][:,5:].any()
                print('gate',label,mode,tick,ok,err,flush=True)
                passed &= ok
        if not passed and tick==6:
            raise RuntimeError('100 ms gate')
    (out/'finished').touch(exist_ok=False)
