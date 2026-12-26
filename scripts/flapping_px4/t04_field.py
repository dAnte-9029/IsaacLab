"""Decision-aligned descriptive comparisons, development only."""
from t04_tables import *
from t02_data import lock,read
from t02_prepare import clock


def events():
    _,dev=lock()
    src=ROOT/'logs/t02_r01'
    x=pd.read_parquet(src/'motion.parquet',filters=[('clock','==','source')])
    assert x.part.eq('dev').all() and x.key.nunique()==81 and x.date.nunique()==13
    assert all(dev[k]['flight_date']==day for k,day in zip(x.key,x.date))
    assert not x.date.isin(['2026-09-27','2026-09-29']).any()
    closure=pd.read_parquet(src/'closure.parquet').query("clock=='source'").set_index('index')
    x['intP']=closure.integrated
    past=np.load(src/'design.npz')['past'][x.index].reshape(len(x),4,20)
    np.testing.assert_allclose(past[:,0,8],x.p0)
    for j,name in enumerate('north0 east0 down0 u0 v0 w0 bank theta P Q R hz motor L Rt rud air refRoll refPitch refYaw'.split()):
        x[name]=past[:,0,j]
        x['trend'+name]=past[:,2,j]
    x['trendD']=(x.trendRt-x.trendL)/2
    x['trendS']=(x.trendRt+x.trendL)/2
    x['hallOK']=x.phase0.notna()
    for label,h in [('diff','500'),('motor','1000')]:
        d=x[(x.family==h)&x.labels.str.contains(label+'[+-]')].copy()
        d['positive']=d[label+'_mean']>0
        if label=='diff':
            assert (len(d),d.intP.count(),d.hallOK.sum())==(905,905,308)
            for k,g in d.groupby('key'):
                q=read(k,'q')['q']
                yaw=np.unwrap(Rotation.from_quat(q[['q[1]','q[2]','q[3]','q[0]']]).as_euler('xyz')[:,2])
                f=lambda t:np.interp(t,clock(q),yaw)
                d.loc[g.index,'yaw']=np.degrees(f(g.stop)-f(g.t))
        else:
            assert (len(d),d.context.sum())==(394,393)
        d.to_parquet(root/(label+'.parquet'))
        yield label,d


def compare():
    groups=[]; daily=[]; support=[]; uncertainty=[]
    coverage=[]
    for label,d in events():
        lat=label=='diff'
        for date,g in d.groupby("date"):
            coverage.append(dict(label=label,date=date,windows=len(g),flights=g.key.nunique(),history=g.context.sum(),
                                 positive=g.positive.sum(),hall=g.hallOK.sum(),both=(g.groupby("key").positive.nunique()==2).sum()))
        y='p intP roll r yaw course side height'.split() if lat else 'pitch front height tas climb q'.split()
        features='P Q R bank theta u0 v0 down0 air hz preP preFront trendD trendS trendrud trendmotor motor_mean common_mean diff_mean rudder_mean'.split()
        strata={'all':d,'history':d[d.context],'hall':d[d.hallOK],'unknown':d[~d.hallOK]}
        for col in (['P','R','bank','preP','trendD','rudder_mean'] if lat else ['Q','theta','down0','preFront','trendmotor','common_mean']):
            for sign in [-1,1]:
                strata[col+str(sign)]=d[(d[col]>0)==(sign>0)]
        for j in range(4):
            strata['phase'+str(j)]=d[np.floor(d.phase0*4)==j]
        for name,sub in strata.items():
            for positive,g in sub.groupby('positive'):
                groups.append(dict(label=label,stratum=name,pos=positive,n=len(g),flights=g.key.nunique(),days=g.date.nunique(),
                                   **g[y+features].mean().to_dict()))
        # Exact coarse cells, no pooled regression. Other commands are retrospective descriptors.
        for level in ['day','state','joint']:
            h=d[d.context].copy()
            cols=['date']
            if level!='day':
                for col in (['P','R','bank','trendD'] if lat else ['Q','down0','preFront','trendmotor']):
                    h['b'+col]=h[col]>0
                    cols.append('b'+col)
                h['speed']=h.air>=8.7
                cols+=['speed','hallOK']
            if level=='joint':
                for col in ['common_mean','rudder_mean','motor_mean' if lat else 'diff_mean']:
                    h['b'+col]=h[col]>0
                    cols.append('b'+col)
                h['sector']=np.floor(h.phase0*4).fillna(-1)
                cols+=['sector']
            h['cell']=h.groupby(cols).ngroup()
            cells=h.groupby('cell').positive.nunique()
            matched=h[h.cell.isin(cells[cells==2].index)]
            support.append(dict(label=label,level=level,total=len(cells),both=(cells==2).sum(),n=len(matched),
                                flights=matched.key.nunique(),days=matched.date.nunique(),positive=matched.positive.sum()))
            if matched.empty: continue
            avg=matched.groupby(['date','cell','positive','key'])[y].mean().groupby(level=[0,1,2]).mean()
            gap=(avg.xs(True,level=2)-avg.xs(False,level=2)).groupby(level=0).mean()
            for day,row in gap.iterrows():
                g=matched[matched.date==day]
                daily.append(dict(label=label,level=level,day=day,n=len(g),flights=g.key.nunique(),positive=g.positive.sum(),
                                  bothFlights=(g.groupby('key').positive.nunique()==2).sum(),**row.to_dict()))
            for col in y:
                v=gap[col].dropna()
                delete=(v.sum()-v)/(len(v)-1) if len(v)>1 else v*np.nan
                uncertainty.append(dict(label=label,level=level,response=col,gap=v.mean(),positiveDays=(v>0).sum(),
                                        days=len(v),low=v.min(),high=v.max(),deleteMin=delete.min(),deleteMax=delete.max()))
    save(coverage,"coverage")
    for name,data in zip(['groups','daily','support','gaps'],[groups,daily,support,uncertainty]): save(data,name)


if __name__=='__main__': compare()
