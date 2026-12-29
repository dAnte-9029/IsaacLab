from account import *
import corrected
import prescribe

class Files:
    def __truediv__(self,name):
        if name[:3] in ('D1t','D2t') and name[3:] in ('R30.npz','N30.npz','S30.npz'):
            return work/'r02'/name.replace('30.','240.')
        return work/name

def limits(z,y,F,mode):
    errors=[z['link_velocity']-z['goal'][:,:3],z['omega']-z['goal'][:,3:],y['eps'][:,:3],y['eps'][:,3:]]
    tol=[.03,.03,.01,.002]
    if mode=='N':
        errors.extend([y['actual'][:,:3],y['actual'][:,3:],z['joint']-F['joint'],z['joint_velocity']-F['joint_velocity']])
        tol.extend([.01,.002,.001,.05])
    assert not z['flags'][:,5:].any()
    x=np.stack([abs(e).max(1) for e in errors],1)
    fail=np.nonzero(x>=tol)
    i=fail[0][0] if len(fail[0]) else None
    return dict(first=t[i] if i else np.nan,valid=t[i-1] if i else t[-1],
        cause='v w Jclose Kclose J K joint rate'.split()[fail[1][0]] if i else '',
        **dict(zip('v w Jclose Kclose J K joint rate'.split(),x.max(0))))

def diagnose(key,z,F,y,f,old=False):
    # The inverse sees air-relative velocities. Lagged residual is relative
    # to the adjusted prediction, not relative to the next prescribed state.
    state={k:z[k][:-1] for k in ['quat','joint','joint_velocity','link_velocity','omega']}
    arg=(state,z['goal'][1:],z['constraint'],z['total'])
    actual=evaluate(z,np.zeros(3))
    X=np.c_[actual['P'],actual['H']]
    raw=corrected.inverse(*arg,None)[1]
    adjusted=raw.copy()
    for i in range(1,240):
        adjusted[i]+= (1 if old else -1)*(X[i]-adjusted[i-1])
    prev=np.vstack([X[0],adjusted[:-1]])
    applied,pred=(prescribe.inverse(*arg,prev,True) if old else corrected.inverse(*arg,prev))
    close(adjusted,pred,atol=1e-12)
    delta=X[1:]-pred
    # Difference between predicted joint kinematics and measured next node.
    j,d=state['joint'].copy(),state['joint_velocity'].copy()
    pos,rate=z['constraint'].T
    gap=pos-j[:,0]
    j[:,:2]+=(dt*rate+.6*gap)[:,None]*[1,-1]
    d[:,:2]=(rate+.25*gap/dt)[:,None]*[1,-1]
    A=y['A']
    joint=book(*fk(A[1:],z['goal'][1:,:3],z['goal'][1:,3:],z['joint'][1:],z['joint_velocity'][1:]),A[1:])
    target=np.c_[joint['P'],joint['H']]
    # Isolate pose prediction from joint prediction.
    B=A[:-1]@Rotation.from_rotvec(dt*z['goal'][1:,3:]).as_matrix()
    ctrl=book(*fk(B,z['goal'][1:,:3],z['goal'][1:,3:],z['joint'][1:],z['joint_velocity'][1:]),B)
    effect=np.c_[ctrl['P'],ctrl['H']]-raw
    load=y['I']-f['I']
    dp=y['state']-f['state']
    dp-=dp[0]
    resid=f['eps']-y['eps']
    close(dp-load+resid,y['actual'],atol=1e-10)
    pose=Rotation.from_matrix(tr(A)@f['A']).magnitude()*deg
    for end in (1,48,96,144,192,240):
        sl=slice(0,end)
        def pk(x):
            return peak(x[sl])
        data=dict(**key,step=end,pose=pose[end],dx=peak(y['x'][end]-f['x'][end]-y['x'][0]+f['x'][0]),
            cmdF=pk((applied-z['support'])[:,:3]),cmdM=pk((applied-z['support'])[:,3:]),
            predJ=pk(j-z['joint'][1:]),predRate=pk(d-z['joint_velocity'][1:]),
            wingRate=pk(d[:,:2]-z['joint_velocity'][1:,:2]),v=pk(z['link_velocity'][1:]-z['goal'][1:,:3]),
            w=pk(z['omega'][1:]-z['goal'][1:,3:]),move=pk(y['loadErr'][1:,3:]))
        for name,cols in [('P',slice(3)),('H',slice(3,6))]:
            e=delta[sl,cols]
            idx=np.argmax(abs(y['actual'][end,cols]))
            for k,x in [('applied',y['actual']),('need',y['need']),('state',dp),('aero',-load),('balance',resid)]:
                data[name+k]=x[end,cols][idx]
            data.update({name+k:v for k,v in dict(axis=idx,error=peak(e),bias=peak(e.mean(0)),
                lag=peak(np.diff(e,axis=0)) if end>1 else np.nan,
                raw=pk((X[1:]-raw)[:,cols]),joint=pk(effect[:,cols]),pose=pk((target-raw-effect)[:,cols]),
                follow=pk((X[1:]-target)[:,cols]),closure=pk((delta-np.diff(y['eps'],axis=0))[:,cols])).items()})
        tables['drift'].append(data)

def snapshot_check(label,o):
    rows={}
    load_snapshot(rows,o)
    pilot=label in ('D1t','D2t')
    root=work/('pilot' if pilot else 'rest')
    labels=[f'D{i}{w}' for i in range(1,7) for w in 'tb' if ((i<=2 and w=='t')==pilot)]
    start=3*labels.index(label)
    with np.load(root/'start.npz') as snap:
        for k,v in rows.items():
            if k in ('common','steps'):
                assert snap[k]==v[0]
                continue
            x=np.stack(v)
            if k=='root':
                x[:,:3]+=np.array(json.loads((root/'plant.json').read_text())['origins'])[start:start+3]
            np.testing.assert_array_equal(x,snap[k][start:start+3])

def audit_inverse(key,z,mode,old):
    state={k:z[k][:-1] for k in ['quat','joint','joint_velocity','link_velocity','omega']}
    args=(state,z['goal'][1:],z['constraint'],z['total'])
    y=evaluate(z,np.zeros(3))
    X=np.c_[y['P'],y['H']]
    raw=corrected.inverse(*args,None)[1]
    def residual(s):
        pred=raw.copy()
        for i in range(1,len(raw)):
            pred[i]+=s*(X[i]-pred[i-1])
        prev=np.vstack([X[0],pred[:-1]])
        calc=prescribe.inverse(*args,prev,True) if s>0 else corrected.inverse(*args,prev)
        return abs(calc[0]-z['support'])
    sign0=1 if old else -1
    e=residual(sign0)
    other=residual(-sign0)
    assert peak(e)<peak(other)
    tables['inverse'].append(dict(**key,mode=mode,version='pilot' if old else 'uniform',
        force=peak(e[:,:3]),moment=peak(e[:,3:]),oppositeForce=peak(other[:,:3]),oppositeMoment=peak(other[:,3:])))
