"""Independent clock, support and blinded-tape checks. Never reads raw log paths."""
from plan import *

base=pd.read_parquet(ROOT/'index/supports.parquet')
base=base[base.family.isin(['500','1000'])].copy()
assert base.part.eq('dev').all()
base['flight']=base.groupby('date').key.rank(method='dense').astype(int)
report=base.groupby(['date','flight','family','status']).size().unstack(fill_value=0)
report['before_greedy']=base.groupby(['date','flight','family']).candidates.first()
report['after_greedy']=report.drop(columns='before_greedy').sum(axis=1)
checks=[]
for key,b in z.groupby('key'):
    d=read(key,names)
    st=d['state']
    p=st.state_publication_us.to_numpy()
    h=d['h']
    et=clock(d['e'])
    ft=clock(d['f'])
    assert (np.diff(et)>0).all() and (np.diff(ft)>0).all()
    for r in b.itertuples():
        t=r.t
        x=data[r.Index]
        mask={}
        for name,a in d.items():
            if name in ('m','s'):
                mask[name]=a[a.timestamp_us<r.stop]
            else:
                ts=a.state_publication_us if name=='state' else a.availability_us if name in ('e','f') else a.timestamp_us
                mask[name]=a[ts<=t]
        blind=inputs(r,mask)
        for field in blind:np.testing.assert_equal(blind[field],x[field])
        if x['long'] is not None:
            for field,val in inputs(r,mask,60).items():np.testing.assert_equal(val,x['long'][field])
        i=p.searchsorted(t-(1000000 if x['long'] is not None else 500000),'right')-1
        seg=st.iloc[i:r.origin+1]
        assert seg.nav_state.eq(3).all() and seg.valid_status.all() and not seg.failsafe.any()
        assert seg.segment_id.nunique()==1
        events=mask['h']
        enc=mask['e']
        if not r.slow:
            j=np.searchsorted(events.timestamp_us.values,r.H)
            assert events.timestamp_us.iloc[j]==r.H and events.in_reviewed_flight.iloc[j]
            assert et[0]<=r.H<=et[len(enc)-1] and t-r.H<450000
            count=enc.total_count.values[et.searchsorted(r.H)-1:].astype(float)
            assert (np.diff(count)>=0).all() and (np.diff(count)<=2048).all()
            if j and events.timestamp_us.iloc[j-1]>=r.start:
                assert events.pulse_count.iloc[j]==events.pulse_count.iloc[j-1]+1
                assert abs(x['double'])<.12
        assert r.scoreOK and r.eligible
        checks.append(dict(day=r.date,h=r.family,blind=1,bracket=int(not r.slow),fallback=int(not r.slow and np.isnan(r.phase0)),
                 long=int(x['long'] is not None),paired=int(np.isfinite(x['double'])),d1=int(r.eligible)))
a=pd.DataFrame(checks)
print(a.sum(numeric_only=True))
save(report.reset_index(),'support')
save(a.groupby(['day','h']).sum().reset_index(),'clocks')
