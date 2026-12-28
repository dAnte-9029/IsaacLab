"""Keep per-window predictions, trajectory errors, timing and cut-in details locally."""
from score import *
from scipy.integrate import trapezoid
import sys

cols='pitch parallel q roll p r yaw course right front side climb height north east hz turn speed tas vzInt deriv pitchInt'.split()
fields='euler position velocity root_com link_velocity omega phase frequency momentum flags joint joint_velocity actual decoded target limited total tail constraint alpha governed history'


def first(mask):
    idx=np.flatnonzero(mask)
    return idx[0] if len(idx) else np.nan


def beats(i,x,y):
    r=g.loc[i]
    d=flight(r.key)
    h=d['h']
    h=h[(h.timestamp_us>=r.t)&(h.timestamp_us<=r.stop)]
    et=clock(d['e'])
    count=np.interp(h.timestamp_us,et,d['e'].total_count)/(4096*r.ratio)
    grid=np.arange(len(y['turn']))/480
    for j,dt in enumerate(np.diff(h.timestamp_us)/1e6):
        if j>=3: break
        if not (.18<=dt<=.45 and abs(np.diff(count)[j]-1)<=.12 and np.diff(h.pulse_count)[j]==1):continue
        a=(h.timestamp_us.iloc[j]-r.t)/1e6
        t=a+dt*np.linspace(0,1,129)
        ph=np.interp(t*1e6+r.t,et,d['e'].total_count)/(4096*r.ratio)-count[j]
        row={'beat':j+1,'seconds':dt}
        for col in ['q','climb','pitch','parallel']:
            def calc(arr):
                v=np.interp(t,grid,arr)
                avg=trapezoid(v,t)/dt
                h1=2*trapezoid((v-avg)*np.exp(-2j*np.pi*ph),t)/dt
                return avg,h1
            ay,hy=calc(y[col])
            ax,hx=calc(x[col])
            row.update({col+'Mean':ax-ay,col+'Amp':abs(hx),col+'Observed':abs(hy),col+'Angle':np.angle(hx*np.conj(hy),deg=True)})
            if col in ('q','climb'):
                u=x['turn']+data[i]['phi']
                cycles=np.arange(np.ceil(u[0]),np.floor(u[-1]))
                if len(cycles)>j:
                    pred=np.interp(cycles[j]+ph,u,x[col])
                    row[col+'PhaseRMSE']=np.sqrt(np.mean((pred-np.interp(t,grid,y[col]))**2))
        yield row


def evaluate(stage):
    summaries,curves,details,cycles,failures=[],[],[],[],[]
    labels={i:[truth(i),truth(i,True)] for i in (z.index if stage=='extra' else main.index)}
    for (i,day,k,rud,wind,tag,v),a,m in rows(stage,fields):
        r=g.loc[i]
        meta=dict(i=i,day=day,key=r.key,group=r.group,wind=wind,tag=tag,rud=rud,k=k,branch=v)
        x=predict(i,a,m,tag=='COM')
        y,pub=labels[i]
        n=len(x['q'])-1
        at=np.array([0,1,2,48,96,240]+([480] if n==480 else []))
        flags=a['flags']
        bad=first(failure(flags))+1
        tape=m['tape'][-n//8:]
        delta=abs(tape-tape[0])
        joint=np.degrees(a['actual'][:,[1,2,0]])
        desired=np.degrees(a['decoded'][:,[2,3,1]])
        arm=(a['velocity']-a['link_velocity'])*D
        link=a['link_velocity']*D+m['w']
        system=a['momentum']*D/mass+m['w']
        obsR=R.from_euler('xyz',y['angles']).inv()
        modR=R.from_euler('xyz',x['angles']).inv()
        vector=modR.apply(x['vel']-y['vel'])
        project=modR.apply(y['vel'])-obsR.apply(y['vel'])
        np.testing.assert_allclose((vector+project)[:,:2],np.c_[x['front']-y['front'],x['side']-y['side']],atol=1e-6)
        high=np.abs(np.degrees(x['angles'][:,:2])).max(axis=1)>25
        leave=high|(abs(x['climb'])>2)|(x['speed']<4)|(x['speed']>12)|(x['front']<3)|(x['hz']<2.5)|(x['hz']>5.5)
        limit=np.degrees(.7105)
        record=dict(**meta,fail=bad/480,last=(bad-1 if np.isfinite(bad) else n)/480,leave=first(leave)/480,
                    **{reason:(first(flags[:,j])+1)/480 for j,reason in enumerate('ground tilt route heightTask timeout contact nonfinite'.split())},
                    motor=first(delta[:,0]>0)/60,tail=first(delta[:,1:].max(1)>0)/60,lim=a['limited'].mean(),
                    clip=(abs(m['raw'])>limit).any(),sat=(abs(joint)>=limit-.5).any(),
                    lag=abs(desired-joint).max(),s0=joint[0,:2].mean(),d0=(joint[0,0]-joint[0,1])/2,
                    sEnd=joint[-1,:2].mean(),dEnd=(joint[-1,0]-joint[-1,1])/2,
                    peakLag=(np.argmax(x['q'])-np.argmax(y['q']))/480,
                    cycleGrowth=abs(x['turn'][-1]-y['turn'][-1])-abs(x['turn'][96]-y['turn'][96]),
                    vPoint=np.linalg.norm(arm,axis=1).max(),vSystem=np.linalg.norm(system-link,axis=1).max(),
                    qRMSE=np.sqrt(np.mean((x['q']-y['q'])**2)),qInt=integral(x['q']-y['q'])[-1],
                    coupling=x['pitchInt'][-1]-x['pitch'][-1]+x['pitch'][0],
                    obsCoupling=y['pitchInt'][-1]-y['pitch'][-1]+y['pitch'][0])
        failures.append(record)
        for j in at:
            details.append(dict(**meta,step=j,**{c:x[c][j] for c in cols},
                        **{c+str(l):val for c in ['total','tail','joint','joint_velocity','constraint','actual','history']
                           for l,val in enumerate(a[c][min(j if len(a[c])==n+1 else max(0,j-1),n)])},
                        alpha=a['alpha'][max(0,j-1)],governed=a['governed'][j]))
        for j in at[3:]:
            item=dict(**meta,ms=round(j*1000/480),ok=not bad<=j,vector=vector[j,0]-vector[0,0],projection=project[j,0]-project[0,0],
                      sideVector=vector[j,1]-vector[0,1],sideProject=project[j,1]-project[0,1])
            for c in cols:
                for prefix,o in [('',y),('pub_',pub)]:
                    err=x[c][[0,j]].astype(float)-o[c][[0,j]]
                    if c in ('yaw','course'):err=(err+180)%360-180
                    item[prefix+c]=err[1]-err[0]
                    if not prefix:
                        item['start_'+c],item['end_'+c]=err
                        item['pred_'+c]=float(x[c][j])-x[c][0]
            summaries.append(item)
        ix=np.arange(n+1)
        curve=pd.DataFrame(dict(step=ix,**meta,**{c:(x[c]-x[c][0])-(y[c]-y[c][0]) for c in cols},ok=~(ix>=bad)))
        curves.append(curve)
        if not r.slow and not np.isfinite(bad):
            cycles.extend(dict(**meta,**row) for row in beats(i,x,y))
    for name,frame in [('end',pd.DataFrame(summaries)),('flags',pd.DataFrame(failures)),('cuts',pd.DataFrame(details)),('beat',pd.DataFrame(cycles)),('curve',pd.concat(curves))]:
        frame.to_parquet(L/(stage+name+'.parquet'),index=False)
    print(stage,len(failures),pd.DataFrame(failures).fail.count(),len(cycles))


if __name__=='__main__':
    for stage in sys.argv[1:]:evaluate(stage)
