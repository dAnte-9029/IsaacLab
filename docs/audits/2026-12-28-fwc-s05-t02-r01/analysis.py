import sys
from design import *
from score import truth, predict, failure, integral, rows

def archive(stage):
    for path in sorted((L/stage).glob('b*meta.npz')):
        with np.load(path) as f: meta=dict(f)
        if len(meta['tape'][0])!=60: continue
        for v in ('4' if stage=='fit' else 'M' if meta['batch'][0,-1]=='N' else '0M4'):
            with np.load(path.with_name(path.name.replace('meta',v))) as f:
                a={c:f[c] for c in fields.split()}
            for j,(i,d,k,r,w,t) in enumerate(meta['batch']):
                if (stage=='fit' and int(k)) or t=='alt' or (t=='G' and not int(r)):continue
                yield (int(i),d,int(k),int(r),w,'0',v),{c:y[:,j] for c,y in a.items()}, {c:meta[c][j] for c in ['raw','w','tape']}

fields='euler omega frequency phase position link_velocity flags actual joint total tail decoded'
metrics='pitch parallel climb q roll yaw r'.split()
def wrap(a):
    return (a+180)%360-180

def augment(x):
    roll=x['angles'][:,0]
    for k,u in dict(Q=x['q'],R=x['r'],P=x['p'],rollTerm=x['q']*(np.cos(roll)-1),yawTerm=-x['r']*np.sin(roll)).items():
        x[k]=np.degrees(integral(u))
    np.testing.assert_allclose(x['pitchInt'],x['Q']+x['rollTerm']+x['yawTerm'],atol=1e-5)
    x['closure']=x['pitch']-x['pitch'][0]-x['pitchInt']
    return x

def measure(seq):
    obs={i:augment(truth(i)) for i in windows.index}
    out=[]
    for (i,d,k,r,w,b,v),a,m in seq:
        assert i in obs and windows.at[i,'date']==d and k==(maps.at[d,'best'] if r else 0)
        x=augment(predict(i,a,m))
        y=obs[i]
        np.testing.assert_array_equal(a['actual'],a['joint'][:-1,2:])
        np.testing.assert_allclose(x['vel'][0],data[i]['p'],atol=3e-6)
        np.testing.assert_allclose(x['angles'][0],__import__('plan').R.from_quat(data[i]['q']).as_euler('xyz'),atol=2e-6)
        np.testing.assert_allclose([x[c][0] for c in 'pqr'],data[i]['w'],atol=3e-6)
        np.testing.assert_allclose(x['hz'][0],data[i]['f'][0],atol=1e-6)
        phase=a['phase'][0]/(2*np.pi)
        assert abs(phase-data[i]['phi'])<1e-6
        joint=np.degrees(a['actual'])
        leave=(np.abs(np.degrees(x['angles'][:,:2])).max(axis=1)>25)|(abs(x['climb'])>2)|(x['speed']<4)|(x['speed']>12)|(x['front']<3)|(x['hz']<2.5)|(x['hz']>5.5)
        for n in (48,96,240):
            z=dict(i=i,day=d,key=g.at[i,'key'],group=g.at[i,'group'],rud=r,wind=w,branch='M' if not k else v,
                   b=int(b),ms=n*1000//480,fail=failure(a['flags'][:n]).any(),leave=leave[:n+1].any(),
                   near=(abs(joint[:n])>=np.degrees(.7105)-.5).any(),clip=(abs(m['raw'])>np.degrees(.7105)).any(),
                   s0=joint[0,1:].mean(),diff0=(joint[0,1]-joint[0,2])/2,phase=phase,
                   qRMSE=np.sqrt(np.mean((x['q'][:n+1]-y['q'][:n+1])**2)))
            for c in metrics+['Q','R','P','pitchInt','rollTerm','yawTerm','closure']:
                for prefix,h in [('sim',x),('obs',y)]:
                    z[prefix+c]=h[c][n]-h[c][0]
                z[c]=z['sim'+c]-z['obs'+c]
                z['end'+c]=wrap(x[c][n]-y[c][n]) if c in ['roll','yaw'] else x[c][n]-y[c][n]
            for prefix,h in [('sim',x),('obs',y)]:
                for c in 'pitch yaw course tas climb q r hz'.split():
                    z[prefix+'0'+c]=h[c][0]
                z[prefix+'0gap']=wrap(h['yaw'][0]-h['course'][0])
            for c in ['total','tail']:
                for suffix,j in [('Z',2),('My',4)]:
                    z[c+suffix]=-a[c][:n,j].mean()
            assert np.isfinite([z[c] for c in metrics]).all()
            out.append(z)
    return pd.DataFrame(out)

def old():
    fit=pd.read_pickle(L/'fit_scores').query('k==0')
    ref={}
    for (i,d,k,r,w,b,v),a,m in archive('fit'):
        assert g.at[i,'date']!=d and i in train.index and k==r==0 and w=='Wt'
        ref[i,d]=m['tape']
        assert np.ptp(m['tape'][:,1:],axis=0).max()==0
        np.testing.assert_allclose(m['tape'][:,0],np.clip(F.at[d,'a']+F.at[d,'b']*data[i]['u'][:,0],0,5))
        np.testing.assert_allclose(m['raw'],np.broadcast_to([6.21644747,1.8839371,.3731725],(60,3)),atol=1e-7)
        e=-np.degrees(float(a['euler'][-1,1])-a['euler'][0,1])-np.diff(truth(i)['pitch'][[0,-1]])[0]
        np.testing.assert_allclose(abs(e),fit[(fit.i==i)&(fit.day==d)].pitch.iloc[0],atol=1e-6)
    print('fit',len(ref),flush=True)
    assert len(ref)==len(fit)==180
    df=measure(q for stage in ['pilot','eval'] for q in archive(stage))
    print(df.query('ms==500').groupby(['wind','rud','branch']).fail.agg(['size','sum']))
    assert len(df)==3666 and not df.duplicated(['i','wind','rud','branch','ms']).any()
    for r,goal in [(0,10.788),(10,10.835)]:
        a=df.query("group=='mixed' and ms==500 and wind=='Wt' and rud==@r and branch!='0'")
        if r:a=a[a.branch=='4']
        u=a.pitch.abs().groupby([a.day,a.key]).mean().groupby(level=0).mean().mean()
        assert abs(u-goal)<.0006
        print(r,u,a[['closure','Q','rollTerm','yawTerm']].mean())
    df.to_pickle(root/'old')

if __name__=='__main__' and sys.argv[1]=='old': old()

def ranked(a):
    common=a[~a.groupby('i').fail.transform('any')]
    avg=common.groupby(['b','date','key']).pitch.mean().groupby(['b','date']).mean().groupby('b').mean()
    rank=a.groupby('b').fail.sum().to_frame().join(avg).reset_index()
    rank['absB']=rank.b.abs()
    rank['tie']=rank.duplicated(['fail','pitch'],keep=False)
    rank['common']=common.i.nunique()
    rank=rank.sort_values(['fail','pitch','absB','b'])
    return rank.assign(rank=np.arange(1,len(rank)+1))

def fresh(mode,choice):
    path=root/mode/('eval' if mode=='g' else 'fit')
    expected={(*j,v) for j in tasks(mode,choice) for v in ('0M4' if mode=='g' else '4')}
    for job,a,m in rows(path.resolve(),fields):
        expected.remove(job)
        i,d,k,r,w,b,v=job
        assert (d!=windows.at[i,'date'])==(mode=='fit')
        np.testing.assert_array_equal(a['actual'],a['joint'][:-1,2:])
        np.testing.assert_allclose(m['w'],data[i]['wind'] if w=='Wt' else 0)
        np.testing.assert_allclose(m['tape'][:,0],np.clip(F.at[d,'a']+F.at[d,'b']*data[i]['u'][:,0],0,5))
        desired=m['raw'][30:]
        if not k or v!='4': desired=np.broadcast_to(desired[0],desired.shape)
        np.testing.assert_allclose(np.degrees(a['decoded'][:,[2,3,1]]),desired.repeat(8,axis=0),atol=2e-5)
        yield job,a,m
    assert not expected

def choose():
    baseline=pd.read_pickle(L/'fit_scores').query('k==0').assign(b=0)
    obs={i:np.diff(truth(i)['pitch'][[0,-1]])[0] for i in train.index}
    new=[]
    for (i,d,k,r,w,b,v),a,m in fresh('fit',{}):
        err=abs(-np.degrees(float(a['euler'][-1,1])-a['euler'][0,1])-obs[i])
        new.append(dict(i=i,day=d,date=g.at[i,'date'],key=g.at[i,'key'],b=int(b),pitch=err,
                        fail=failure(a['flags']).any() or not np.isfinite(err)))
    fit=pd.concat([baseline,pd.DataFrame(new)],ignore_index=True)
    assert len(fit)==900 and fit.groupby(['day','i']).b.nunique().eq(5).all()
    rank=pd.concat([ranked(a).assign(day=d) for d,a in fit.groupby('day')])
    print(rank.to_string(index=False))
    save(rank,'ranks')
    pd.to_pickle(rank[rank['rank']==1].set_index('day').b.to_dict(),root/'choice')

def collect():
    choice=pd.read_pickle(root/'choice')
    a=pd.read_pickle(root/'old')
    new=measure(pair for mode in ('nm','g') for pair in fresh(mode,choice))
    selected=pd.concat([new,a[a.day.map(choice)==0]],ignore_index=True)
    assert len(selected)==len(a) and (selected.b==selected.day.map(choice)).all()
    print('eval new',len(new)//3)
    selected.to_pickle(root/'selected')

if __name__=='__main__':
    if sys.argv[1]=='choose': choose()
    if sys.argv[1]=='collect': collect()
