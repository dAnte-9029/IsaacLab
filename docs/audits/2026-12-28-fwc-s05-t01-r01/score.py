"""Scoring only. The native worker never imports the observation labels here."""
from plan import *
from t02_motion import ridge,weights
from scipy.integrate import cumulative_trapezoid
from functools import lru_cache

D=np.array([1,-1,-1])
metrics=['pitch','parallel','q']
fitcols=['pitch','roll','parallel','q']
scales=np.array([1,2,.2,.4])
mass=sum(json.loads((L/'check/plant.json').read_text())['mass'])


def rows(stage,fields):
    for path in sorted((L/stage).glob('b*meta.npz')):
        with np.load(path) as f: meta=dict(f)
        for v in '0M4':
            file=path.with_name(path.name.replace('meta',v))
            if not file.exists():continue
            with np.load(file) as f: a={key:f[key] for key in fields.split()}
            for slot,(i,day,k,rud,wind,tag) in enumerate(meta['batch']):
                yield (int(i),day,int(k),int(rud),wind,tag,v),{name:y[:,slot] for name,y in a.items()}, {name:y[slot] for name,y in meta.items() if name in ['tape','w','raw']}


def axes(i):
    psi=R.from_quat(data[i]['q']).as_euler('xyz')[2]
    return R.from_euler('z',psi).as_matrix()


def failure(flags):
    return flags[:,[0,1,4,5,6]].any(axis=1)


def linear(ts,y,t):
    return np.stack([np.interp(t,ts,v,left=np.nan,right=np.nan) for v in y.T],axis=-1)


@lru_cache(maxsize=2)
def flight(key):
    return read(key,'p q w h e f tas vert')


def truth(i,pub=False):
    r=g.loc[i]
    d=flight(r.key)
    def ts(key):
        frame=d[key]
        if pub and key in ['e','f']:return frame.availability_us.values
        if pub or key in ['tas','vert']:return frame.timestamp_us.values
        return clock(frame)
    def get(key,cols):
        t=ts(key)
        a=t.searchsorted(r.t)-1
        b=t.searchsorted(r.stop)+1
        return t[max(0,a):b],d[key][cols].values[max(0,a):b]
    t=r.t+np.arange(int(r.family)*480//1000+1)*1e6/480
    pt,p=get('p',V+['x','y','z'])
    qt,q=get('q',Q)
    wt,w=get('w',W)
    et,c=get('e',['total_count'])
    ft,f=get('f',['frequency_hz'])
    vt,dz=get('vert',['z_deriv'])
    ang=np.unwrap(R.from_quat(q).as_euler('xyz'),axis=0)
    idx=ts('tas').searchsorted(t,'right')-1
    tas=d['tas'].true_airspeed_m_s.values[idx].copy()
    tas[(t-ts('tas')[idx]>200000)|~np.isin(d['tas'].airspeed_source.values[idx],[1,2,3])]=np.nan
    pos=linear(pt,p,t)
    turns=linear(et,c,t)[:,0]/(4096*r.ratio)
    x=channels(i,pos[:,:3],pos[:,3:],linear(qt,ang,t),linear(wt,w,t),linear(ft,f,t)[:,0],turns,tas)
    x['deriv']=integral(-linear(vt,dz,t)[:,0])
    return x


def integral(y):
    return cumulative_trapezoid(y,dx=1/480,initial=0)


def channels(i,v,pos,ang,w,f,turn,tas):
    body=R.from_euler('xyz',ang).inv().apply(v)
    axis=v@axes(i)
    roll,pitch,yaw=np.degrees(np.unwrap(ang,axis=0)).T
    p,q,r=w.T
    return dict(pitch=pitch,roll=roll,yaw=yaw,parallel=axis[:,0],right=axis[:,1],p=p,q=q,r=r,
                front=body[:,0],side=body[:,1],climb=-v[:,2],north=pos[:,0],east=pos[:,1],height=-pos[:,2],
                course=np.degrees(np.unwrap(np.arctan2(v[:,1],v[:,0]))),hz=f,turn=turn-turn[0],
                tas=tas,speed=np.linalg.norm(v,axis=1),vzInt=integral(-v[:,2]),
                pitchInt=np.degrees(integral(q*np.cos(ang[:,0])-r*np.sin(ang[:,0]))),
                vel=v,angles=ang)


def predict(i,a,m,com=False):
    t=np.arange(len(a['omega']))[:,None]/480
    v=a['velocity' if com else 'link_velocity']*D+m['w']
    pos=a['root_com' if com else 'position']*D+t*m['w']
    x=channels(i,v,pos,a['euler']*D,a['omega']*D,a['frequency'],a['phase']/(2*np.pi),np.linalg.norm(v-m['w'],axis=1))
    x['deriv']=x['vzInt']
    return x


def fit():
    records=[]
    obs={i:truth(i) for i in train.index}
    for (i,day,k,_,_,_,_),a,m in rows('fit','euler link_velocity omega flags actual decoded'):
        assert g.at[i,'date']!=day
        y=a['euler']*D
        pred=np.column_stack([np.degrees(y[:,[1,0]]),((a['link_velocity']*D)@axes(i))[:,0],-a['omega'][:,1]])
        err=pred[-1]-pred[0]-np.array([obs[i][c][-1]-obs[i][c][0] for c in fitcols])
        fail=failure(a['flags']).any() or not np.isfinite(err).all()
        records.append(dict(i=i,day=day,k=k,date=g.at[i,'date'],key=g.at[i,'key'],fail=fail,
                            clip=(abs(m['raw'])>40.71).any(),task=a['flags'][:,2:4].any(),**dict(zip(fitcols,abs(err)))))
    x=pd.DataFrame(records)
    assert len(x)==1620 and x.groupby(['day','i']).k.nunique().eq(9).all()
    x.to_pickle(L/'fit_scores')
    ranks=[]
    maps=[]
    for day,y in x.groupby('day'):
        for drop in ['all',*sorted(y.date.unique())]:
            a=y[y.date!=drop]
            common=a[~a.groupby('i').fail.transform('any')]
            assert len(common)
            avg=common.groupby(['k','date','key'])[fitcols].mean().groupby(['k','date']).mean().groupby('k').mean()
            avg['loss']=(avg[fitcols]/scales).mean(axis=1)
            avg['failed']=a.groupby('k').fail.sum()
            avg['task']=a.groupby('k').task.sum()
            avg['clip']=a.groupby('k').clip.sum()
            avg=avg.reset_index().sort_values(['failed','loss','k'])
            ranks.append(avg.assign(day=day,omit=drop,rank=np.arange(1,10),common=len(common)//9))
            if drop=='all':
                best=next(k for k in avg.k if k)
                alt=next(k for k in avg.k if k and np.any(np.sign(K[k])!=np.sign(K[best])))
                maps.append(dict(day=day,a=F.at[day,'a'],b=F.at[day,'b'],**dict(zip(['L','R','rud'],centers[day])),
                                 winner=avg.k.iloc[0],best=best,alt=alt,kL=K[best][0],kR=K[best][1],altL=K[alt][0],altR=K[alt][1]))
    print(pd.DataFrame(maps).to_string())
    save(pd.concat(ranks),'ranks')
    save(pd.DataFrame(maps),'maps')


if __name__=='__main__': fit()
