from index import *
import pickle

g=pd.read_pickle(L/'locked')
z=g[g['rank']>0]
motor=np.load(C/'design.npz')['motor']
frozen=pd.read_parquet(C/'frozen_c1.parquet').query("clock=='source'").set_index(['key','t','family'])
data={}
audit=[]
for k,b in z.groupby('key'):
    d=read(k,names)
    for r in b.itertuples():
        x=inputs(r,d)
        n=len(x['u'])
        np.testing.assert_allclose(x['u'][:,0],motor[r.Index,:n],atol=1e-7)
        masked={a:v if a in ['m','s'] else v[(v.state_publication_us if a=='state' else v.availability_us if a in ['e','f'] else v.timestamp_us)<=r.t] for a,v in d.items()}
        y=inputs(r,masked)
        for field in x: np.testing.assert_equal(x[field],y[field])
        f,gov,_=c1(F.loc[r.date].values,motor[[r.Index],:n],np.array([r.seed]),np.array([r.f0]))
        turn=gov.sum()/60-.0375*(f[0,-1]-r.f0)
        err=np.nan
        if r.eligible:
            old=frozen.loc[(k,r.t,r.family)]
            err=turn-old.cycles-old.D1U_turn
            assert abs(err)<1e-6
        st=d['state']
        t=st.state_publication_us.values
        a=t.searchsorted(r.t-1000000,'right')-1
        longer=a>=0 and st.segment_id.iloc[a]==r.segment and s.fresh(s.tape(d['m'],d['s']),np.array([r.t-1000000]),np.array([r.t]))[0] and st.valid_frequency.iloc[a:r.origin+1].all() and st.nav_state.iloc[a:r.origin+1].eq(3).all()
        if longer and r.date.endswith('13') and {98734722,104517960}<=set(d['h'].timestamp_us):
            longer=st.support_start_us.iloc[a]>104517960 or r.support<98734722
        x['long']=inputs(r,d,60) if longer and not r.slow and r.group=='mixed' and r.rank<=2 else None
        x['late']=inputs(r,d,delay=30000)['phi']
        data[r.Index]=x
        audit.append(dict(i=r.Index,day=r.date,group=r.group,slow=r.slow,wt=np.isfinite(x['wind']).all(),speed=np.linalg.norm(x['p']),f=r.f0,seed=r.seed,err=err,longer=longer,**{a:v for a,v in x.items() if a.endswith('age') or a in ['double','phi']},motorMiss=x['missed'][0],tailMiss=x['missed'][1]))
a=pd.DataFrame(audit)
print(a.describe().T.to_string(),a.groupby('day').wt.sum())
print(z.groupby(['date','group']).key.nunique().unstack(),z[~z.scoreOK].index)
a.to_pickle(L/'audit')
with open(L/'tapes','xb') as fp: pickle.dump(data,fp)
