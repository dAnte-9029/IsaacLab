from analysis import metrics,wrap
from design import *
from stats import interval,primary,repro

limits=dict(zip(primary,repro))
dims=['group','wind','rud','branch','ms']
flags=['fail','leave','near','clip']

def pair(a,b,by):
    j=a.merge(b,on=by+['day','key','i'],suffixes=('A','B'),validate='one_to_one')
    assert len(j)==len(a)==len(b)
    j['lost']=~j.failA&j.failB
    j['rescued']=j.failA&~j.failB
    j['ok']=~(j.failA|j.failB)
    cols=[c+t for c in metrics for t in 'AB']
    j[cols]=j[cols].abs()
    good=j[j.ok]
    counts=[c+t for c in flags for t in 'AB']+['ok','lost','rescued']
    h=by+['day']
    d=j.groupby(h)[counts].sum()
    m=good.groupby(h+['key'])[cols].mean().groupby(h).mean()
    daily=d.join(m).join(good.groupby(h).key.nunique().rename('flights'))
    daily=daily.join(good.groupby(h)[cols].quantile(.9).add_prefix('p90_')).reset_index()
    out=[]
    for k,y in daily.groupby(by):
        windows=good
        for c,v in zip(by,k): windows=windows[windows[c]==v]
        for dense in [0,1]:
            z=y[y.flights>=1+dense]
            if not len(z):continue
            p90=windows[windows.day.isin(z.day)][cols].quantile(.9)
            delta=z[[c+'A' for c in metrics]].values-z[[c+'B' for c in metrics]].values
            lo,hi=interval(delta)
            for t,c in enumerate(metrics):
                v=delta[:,t]
                loo=(v.sum()-v)/max(1,len(v)-1)
                left,right=z[c+'A'].mean(),z[c+'B'].mean()
                screen=(z.flights>=2).sum()>=4 and (v>0).sum()>len(v)/2 and lo[t]>0 and min(loo)>0 and not y.lost.sum()
                out.append(dict(zip(by,k),dense=dense,metric=c,days=len(z),flights=z.flights.sum(),**z[counts].sum().to_dict(),
                                A=left,B=right,gain=v.mean(),pct=100*v.mean()/left,p90A=p90[c+'A'],p90B=p90[c+'B'],
                                low=lo[t],high=hi[t],positive=(v>0).sum(),looMin=min(loo),looMax=max(loo),
                                screen=(screen and v.mean()>limits[c]) if c in limits else None))
    return daily,pd.DataFrame(out)

def diagnostics(x):
    cols=['Q','P','R','rollTerm','yawTerm','pitchInt','closure','pitch','q','r']
    values=['qRMSE','totalZ','tailZ','totalMy','tailMy','s0','diff0']+[p+c for p in ['sim','obs',''] for c in cols]
    for c in metrics+['Q','pitchInt','closure']:
        x['mae_'+c]=x[c].abs()
        x['abs_'+c]=x['end'+c].abs()
        values.extend(['mae_'+c,'abs_'+c])
    by=dims+['version']
    u=x.groupby(by+['day','key'])[values].mean().groupby(by+['day']).mean()
    save(u.groupby(by).mean().reset_index(),'motion')
    a=x[(x.version=='old')&(x.ms==500)&(x.branch=='M')&(x.rud.isin([0,10]))]
    start=[]
    for (group,wind),y in a.drop_duplicates(['i','wind']).groupby(['group','wind']):
        for c in 'pitch yaw course gap tas climb q r hz'.split():
            f=y[['sim0'+c,'obs0'+c]].copy()
            f.columns=['sim','obs']
            err=f.sim-f.obs
            f['error']=wrap(err) if c in ('course','yaw','gap') else err
            f['mae']=f.error.abs()
            if c in ('yaw','course'):
                for side in ['sim','obs']:
                    f[side+'Sin']=np.sin(np.radians(f[side]))
                    f[side+'Cos']=np.cos(np.radians(f[side]))
            m=f.groupby([y.day,y.key]).mean().groupby(level=0).mean().mean()
            if c in ('yaw','course'):
                for side in ['sim','obs']:m[side]=np.degrees(np.arctan2(m[side+'Sin'],m[side+'Cos']))
            start.append(dict(group=group,wind=wind,metric=c,n=len(y),**m[['sim','obs','error','mae']].to_dict()))
    save(pd.DataFrame(start),'initial')

if __name__=='__main__':
    old=pd.read_pickle(root/'old')
    new=pd.read_pickle(root/'selected')
    for col in ['phase','sim0pitch','sim0yaw','sim0course','sim0climb','sim0q','sim0r','sim0hz']:
        cols=['i','wind','rud','branch','ms']
        np.testing.assert_allclose(old.set_index(cols)[col].sort_index(),new.set_index(cols)[col].sort_index(),atol=2e-5)
    daily,summary=pair(old,new,dims)
    daily['b']=daily.day.map(pd.read_pickle(root/'choice'))
    save(daily,'daily')
    save(summary,'summary')
    x=pd.concat([old.assign(version='old'),new.assign(version='selected')])
    diagnostics(x[~x.fail].copy())
    z=x[(x.rud!=0)&(x.ms==500)]
    ds,ss=[],[]
    for p,q in ['0M','M4','04']:
        d,s=pair(z[z.branch==p],z[z.branch==q],['group','wind','rud','version'])
        ds.append(d.assign(pair=p+q))
        ss.append(s.assign(pair=p+q))
    save(pd.concat(ds),'command_days')
    save(pd.concat(ss),'commands')
