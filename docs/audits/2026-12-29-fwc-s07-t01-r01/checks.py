"""Supplementary support, timing, predictable shifts, and command diagnostics."""
from archive import (OUT,np,pd,slots,slot,register,metadata,observe,branch)
from readout import score,deg
from tables import daily,save,summary

def supplement(z,s):
    register_frame=metadata(register())
    loc=slots(register_frame)
    safe=s[~s.discovery]
    d=z[~z.discovery]
    base=d[d.method.isin(['G','hold','Z'])].copy()
    # Z needs G but no history. Recover its own maximal support separately.
    extra=[]
    for rec in safe[~safe.history].itertuples():
        r=next(register_frame.loc[[rec.i]].itertuples())
        y=observe(r)
        assert y['past'] is None
        for w,v in [('Wt','M'),('Wbeta','4')]:
            x=branch(loc[rec.i,w,0],v)
            from readout import nodes,interp,project,avg,waves,grid
            psi=x['turn']
            j=nodes(0,interp(psi,grid,psi[0]+1))
            coeff=project(j,interp(grid,psi,j),interp(grid,x['q'],j))[0]
            f=waves(psi)@coeff
            output=x['q']-(f-avg(j,interp(grid,f,j)))
            for row in score(x,y,{'Z':output},j):
                extra.append(dict(i=rec.i,group=rec.group,day=rec.day,key=rec.key,wind=w,**row))
    maximum=pd.concat([base[(base.method!='Z')|base.history],pd.DataFrame(extra)])
    assert not maximum.duplicated(['i','wind','span','method']).any()
    save(summary(maximum.assign(scope='maximum')),'maximum')
    g=d[d.history & (d.method=='G') & (d.wind=='Wt') & d.span.isin(['J','B'])]
    timing=g.groupby(['group','day','span'])[['start','end','duration','turns','phaseSpan']].agg(['min','mean','max'])
    timing.columns=['_'.join(k) for k in timing.columns]
    save(timing.reset_index(),'timing')
    # Direct minus continuous must be a constant on every interval.
    h=d[d.history & d.method.isin(['direct','cont'])]
    cols=['Q','level','pitch','duration']
    ix=['group','wind','span','day','key','i']
    a,b=[h[h.method==k].set_index(ix)[cols] for k in ['direct','cont']]
    diff=a-b
    np.testing.assert_allclose(diff.Q,diff.level*a.duration*deg,atol=1e-10)
    diff['magnitude']=diff.Q.abs()
    levels=daily(diff.reset_index(),ix[:3],['Q','level','pitch','magnitude'])
    save(levels.groupby(level=[0,1,2]).mean().reset_index(),'constant')
    travel=[]
    for rec in safe.itertuples():
        for rud in [-10,10]:
            tapes=[slot(loc[rec.i,w,rud][0],'tape',loc[rec.i,w,rud][1],0)
                   for w in ['Wt','Wbeta']]
            np.testing.assert_array_equal(*tapes)
            t=tapes[0][30:]*[1,deg,deg,deg]
            row=dict(group=rec.group,day=rec.day,key=rec.key,rud=rud)
            for j,k in enumerate(['motor','common','diff','rudder']):
                row[k+'range']=np.ptp(t[:,j])
                row[k+'travel']=abs(np.diff(t[:,j])).sum()
            travel.append(row)
    u=pd.DataFrame(travel)
    v=daily(u,['group','rud'],list(u.columns[4:]))
    save(v.groupby(level=[0,1]).mean().reset_index(),'travel')

def check_tables():
    def read(name): return pd.read_csv(OUT/(name+'.csv'))
    p=read('paired')
    a=p[p.scope=='all'].reset_index(drop=True)
    b=p[p.scope=='dense'].reset_index(drop=True)
    pd.testing.assert_frame_equal(a.drop(columns='scope'),b.drop(columns='scope'))
    assert (a.days==6).all()
    x=read('scores')
    main=x.query("scope=='common' and group=='mixed'")
    for w in ('Wt','Wbeta'):
        g=main[main.wind==w].set_index(['method','span'])
        for k in 'ZPF':
            assert g.at[(k,'J'),'Q']==g.at[('G','J'),'Q']
        for k in 'PM':
            for metric,span in [('raw','500'),('mean','B'),('mean','J')]:
                assert g.at[(k,span),metric]<=1.05*g.at[('G',span),metric]
        t=a[(a.wind==w)&(a.base=='G')]
        def result(k,span,metric):
            h=t[(t.method==k)&(t.span==span)&(t.metric==metric)]
            assert len(h)==1
            return h.iloc[0]
        assert result('P','200','Q').pct<20
        assert result('M','200','Q').pct>=20 and result('M','200','Q').stable
        assert result('M','late','Q').hi<0
        assert not any(result(k,'500','pitch').stable for k in 'PM')
    print('common support, dense dates, protections and negative decision verified')

if __name__=='__main__': check_tables()
