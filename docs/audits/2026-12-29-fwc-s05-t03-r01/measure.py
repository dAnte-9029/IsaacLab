import sys
from design import windows, data, root, L, pd, np, Path
from score import truth, predict, flight, integral, rows, failure, held, V, clock, Q
from analysis import augment, fields
from direction import scenario, wrap, R

out=Path('logs/fwc_s05_t03')
names=['Wt','Wbeta','Wmirror']
metrics='yaw roll pitch course parallel right climb p q r P Q R rollTerm yawTerm pitchInt'.split()


def wind_table():
    result=[]
    for i,r in windows.sort_values(['key','t']).iterrows():
        d=flight(r.key)
        p,tas=d['p'],d['tas']
        pt,at=p.timestamp_us.values,tas.timestamp_us.values
        edges=np.unique(np.clip(np.r_[pt,at],r.t-500000,r.t))
        weights=np.diff(edges)/500000
        v=held(pt,p[V].values,edges[:-1])
        speed=held(at,tas.true_airspeed_m_s.values,edges[:-1])
        x=data[i]
        np.testing.assert_allclose(np.linalg.norm(weights@v-x['wind']),weights@speed)
        for name in names:
            w,info=scenario(x,name)
            e=np.linalg.norm(v-w,axis=1)-speed
            result.append(dict(i=i,day=r.date,key=r.key,group=r.group,t=r.t,wind=name,
                               north=w[0],east=w[1],bearing=np.degrees(np.arctan2(w[1],w[0])),
                               tasBias=weights@e,tasRMSE=np.sqrt(weights@(e**2)),**info))
    a=pd.DataFrame(result)
    diff=a.groupby(['key','wind'])[['north','east','bearing','t']].diff()
    a['gap_s']=diff.t/1e6
    a['jump']=np.hypot(diff.north,diff.east)
    a['turn']=wrap(diff.bearing)
    a['flight']=a.groupby('day').key.transform(lambda x:pd.factorize(x)[0]+1)
    a['window']=a.groupby(['day','wind']).cumcount()+1
    return a


def kin(x):
    augment(x)
    phi,theta=x['angles'][:,:2].T
    u=x['q']*np.sin(phi)+x['r']*np.cos(phi)
    for c,y in [('roll',x['p']+u*np.tan(theta)),('yaw',u/np.cos(theta))]:
        x[c+'Close']=x[c]-x[c][0]-np.degrees(integral(y))
    return x


def measure(i,name,a,m):
    r=windows.loc[i]
    x,y=kin(predict(i,a,m)),kin(truth(i))
    np.testing.assert_allclose(x['vel'][0],data[i]['p'],atol=3e-6)
    np.testing.assert_allclose(x['tas'][0],np.linalg.norm(data[i]['p']-(0 if name=='W0' else data[i]['wind'])),atol=3e-6)
    np.testing.assert_allclose(m['w'],np.zeros(3) if name=='W0' else scenario(data[i],name)[0],atol=1e-12)
    np.testing.assert_array_equal(a['actual'],a['joint'][:-1,2:])
    sx,sy=[np.sin(h['angles'][:,0]) for h in (x,y)]
    dr=np.degrees(integral(-(x['r']-y['r'])*(sx+sy)/2))
    ds=np.degrees(integral(-(x['r']+y['r'])*(sx-sy)/2))
    np.testing.assert_allclose(dr+ds,x['yawTerm']-y['yawTerm'],atol=1e-9)
    leave=(np.abs(np.degrees(x['angles'][:,:2])).max(axis=1)>25)|(abs(x['climb'])>2)|(x['speed']<4)|(x['speed']>12)|(x['front']<3)|(x['hz']<2.5)|(x['hz']>5.5)
    for n in (48,96,240):
        z=dict(i=i,day=r.date,key=r.key,group=r.group,wind=name,ms=n*1000//480,
               fail=failure(a['flags'][:n]).any(),leave=leave[:n+1].any(),dr=dr[n],ds=ds[n],
               bank=y['roll'][0],turn=y['yaw'][n]-y['yaw'][0])
        for c in metrics:
            err=x[c]-x[c][0]-(y[c]-y[c][0])
            z[c]=err[n]
            z['rmse_'+c]=np.sqrt(np.mean(err[:n+1]**2))
        for pre,h in [('obs',y),('sim',x)]:
            for c in ['rollClose','closure','yawClose']:
                z[pre+c]=max(abs(h[c][:n+1]))
            z[pre+'Jump']=max(abs(np.diff(h['yaw'][:n+1])))
        for k in ['total','tail']:
            for j,c in enumerate('XYZ'):
                z[k+c]=a[k][:n,3+j].mean()*(1 if j==0 else -1)
        yield z


def old():
    result=[]
    for stage in ('pilot','eval'):
        for (i,day,k,r,w,t,v),a,m in rows(stage,fields):
            if i in windows.index and t=='N' and v=='M':
                assert k==r==0 and w=='Wt'
                result.extend(measure(i,w,a,m))
    z=pd.DataFrame(result).set_index(['i','ms']).sort_index()
    ref=pd.read_pickle(root/'old').query('rud==0').set_index(['i','ms']).sort_index()
    assert len(z)==282 and z.index.equals(ref.index)
    for c in 'yaw roll pitch q r Q P R yawTerm rollTerm fail leave'.split():
        np.testing.assert_allclose(z[c],ref[c])
    audits=[]
    for i,r in windows.iterrows():
        d=flight(r.key)
        y=truth(i)
        u=truth(i,True)
        record=dict(i=i)
        for k in 'pqw':
            t=clock(d[k])
            assert (np.diff(t)>0).all() and t[0]<=r.t<r.stop<=t[-1]
            record[k+'Age']=data[i][k+'age']
        t=clock(d['q'])
        ang=R.from_quat(d['q'][Q].values[t.searchsorted(r.t)-1:t.searchsorted(r.stop)+1]).as_euler('xyz')
        jumps=np.diff(np.degrees(ang[:,2]))
        record.update(wraps=(abs(jumps)>180).sum(),rawStep=max(abs(wrap(jumps))))
        for c in ('yaw','roll','pitch'):
            record[c]=np.diff((u[c]-y[c])[[0,-1]])[0]
        audits.append(record)
    audit=pd.DataFrame(audits)
    print(audit.drop(columns='i').describe().T)
    print(z.filter(regex='Close|Jump|closure').describe().T)
    print(z.query("ms==500 and group=='mixed'").groupby(['day','key']).mean(numeric_only=True).groupby(level=0).mean()[['yaw','roll','pitch','Q','dr','ds']])
    audit.to_pickle(out/'clock')
    z.reset_index().to_pickle(out/'old')


if __name__=='__main__':
    if sys.argv[1]=='old':
        old()
    elif sys.argv[1]=='wind':
        a=wind_table()
        print(a.groupby('wind')[['fallback','limit','dv','beta','tasRMSE','jump']].agg(['min','mean','max']).T)
        a.to_pickle(out/'wind')
