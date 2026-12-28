"""Compare on each instrument's own source timestamps. Never score t0+dt without a sample."""
from stats import *
from score import flight,axes,rows

out=[]
for stage in ['pilot','eval']:
    for (i,day,k,rud,wind,tag,v),a,m in rows(stage,'euler link_velocity omega flags'):
        r=g.loc[i]
        if r.group!='mixed': continue
        d=flight(r.key)
        grid=np.arange(len(a['omega']))/480
        for key,col in [('q','pitch'),('p','parallel'),('w','q')]:
            t=clock(d[key])
            j=slice(t.searchsorted(r.t)-1,t.searchsorted(r.stop,'right'))
            times=(t[j]-r.t)/1e6
            df=d[key].iloc[j]
            if key=='q':
                record=R.from_quat(df[Q]).as_euler('xyz',degrees=True)[:,1]
                model=-np.degrees(a['euler'][:,1])
            elif key=='w':
                record=df[W[1]].values
                model=-a['omega'][:,1]
            else:
                axis=axes(i)[:,0]
                record=df[V].values@axis
                model=(a['link_velocity']*[1,-1,-1]+m['w'])@axis
            y0=np.interp(0,times,record)
            err=np.interp(times[1:],grid,model)-model[0]-record[1:]+y0
            for n,(ts,val) in enumerate(zip(times[1:],err)):
                out.append(dict(day=day,key=r.key,i=i,wind=wind,rud=rud,tag=tag,branch=v,metric=col,
                    time=ts,first=n==0,err=val,absErr=abs(val),interval=int(np.ceil(ts*10))))
x=pd.DataFrame(out)
x.to_parquet(L/'instruments.parquet')
by=['wind','tag','rud','branch','metric','interval']
x=pd.concat([x,x[x['first']].assign(interval=0)])
b=x.groupby(by+['day','key','i'])[['time','err','absErr']].mean().reset_index()
save(mean(b,by,['time','err','absErr']).join(x.groupby(by).size().rename('samples')).reset_index(),'samples')
