from score import *
from t02_motion import Y

motion=pd.read_parquet(C/'motion.parquet').query("clock=='source' and family in ['500','1000']").copy()
assert (motion.loc[z.index,'t']==z.t).all()
for key,a in motion.groupby('key'):
    d=read(key,'p q')
    p,q=d['p'],d['q']
    psi=R.from_quat(held(q.timestamp_us.values,q[Q].values,a.t.values)).as_euler('xyz')[:,2]
    v=linear(clock(p),p[V].values,a.stop.values)-linear(clock(p),p[V].values,a.t.values)
    motion.loc[a.index,'parallel']=v[:,0]*np.cos(psi)+v[:,1]*np.sin(psi)
motion['K_parallel']=-motion.parallel
design=dict(np.load(C/'design.npz'))
out=[]
for (day,h),test in z.groupby(['date','family']):
    tr=motion[(motion.date!=day)&(motion.family==h)&motion.context].dropna(subset=[c for c in Y if c!='tas'])
    assert not set(tr.key)&set(test.key)
    test=motion.loc[test.index]
    y=tr[metrics].values
    for name in ['K','H','Z','U']:
        if name=='K':
            err=test[['K_'+v for v in metrics]].values
        else:
            X,T=[design['past'][a.index] for a in (tr,test)]
            if name!='H':
                X=np.c_[X,design['future'][tr.index]]
                T=np.c_[T,design['future'][test.index]*(name=='U')]
            err=ridge(X,y,weights(tr),T)-test[metrics].values
            err[~test.context.to_numpy()]=np.nan
            if name!='Z':
                np.testing.assert_allclose(err[:,[0,2]],test[[name+'_pitch',name+'_q']].values,atol=1e-8)
        out.append(pd.DataFrame(err,columns=metrics).assign(i=test.index,model=name))
for i in z.index:
    y=truth(i)
    np.testing.assert_allclose([y[c][-1]-y[c][0] for c in metrics],motion.loc[i,metrics].to_numpy(float),atol=1e-5)
pd.concat(out).to_pickle(L/'base')
print('C2 matched',len(z))
