"""Continuous three-cycle verification and paired interventions."""
import os
import sys
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from c1a_math import *
from c1a_analyze import state,LIM,M

root=ROOT/os.environ.get('T04_ROOT','logs/t04_r01')
out=C0.parent/'2026-12-26-t04'


def save(rows,name):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.8g')


def check(mode):
    path=root/mode
    df=pd.read_csv(path/'solutions.csv')
    z=dict(np.load(path/'check.npz'))
    err=np.loadtxt(path/'errors')
    assert max(err)<1e-5
    rows=[]; summary=[]
    for i,item in df.iterrows():
        for off in [0,len(df)]:
            k=i+off
            y=state(z,k)
            assert not z['wind'][:,k].any() and not z['clipped'][:,k].any()
            np.testing.assert_allclose(y[0,:34],state(z,i)[0,:34],atol=5e-5)
            edges=sections(z['phase'][:,k])[:4]
            r=residuals(z,k,item.V,3)
            hist=abs(z['history'][:,k]-z['history'][0,k]).max()
            for j,(a,b) in enumerate(zip(edges,edges[1:])):
                avg=average(y,a,b)
                d=point(y,b)-point(y,a)
                mech=max(np.abs(np.r_[d[26]/.01,d[27:29]/.1,d[29:32]/.2,d[32:34]/.05]))
                rows.append(dict(name=item['name'],off=bool(off),beat=j+1,theta=avg[16],error=0 if item['name'].endswith('trim') else avg[16]-item['T'],
                                 beta=avg[18],mech=mech,**dict(zip(RES,r[j])),**dict(zip('df wl wr dr dl dtail dwl dwr'.split(),d[26:34]))))
            if off: continue
            peak=abs(r/LIMIT).max()
            mech=max(row['mech'] for row in rows[-3:])
            theta=max(abs(row['error']) for row in rows[-3:])
            freq=max(abs(y[:,26]-item.f))
            margins=LIM-abs(y[:,29:32]).max(0)
            summary.append(dict(**item.drop('peak').to_dict(),peak=peak,mech=mech,beta=rows[-3]['beta'],
                                thetaErr=theta,fErr=freq,hist=hist,branchMargin=12-abs(item.rud),
                                **dict(zip(['rudMargin','leftMargin','rightMargin'],margins)),
                                passed=peak<=1 and mech<=1 and theta<=.03 and freq<=1e-5 and hist<=1e-6 and
                                not z['flags'][:,k].any() and min(margins)>0))
    save(rows,mode+'_beats')
    save(summary,mode)
    print(err,pd.DataFrame(summary)[['name','Fx','Fz','My','s','peak','thetaErr','passed']].to_string(index=False))


channels='hold f+ f- s+ s- d+ d- r+ r- ++ +- -+ --'.split()
metrics='p dp intP roll coupling r yaw course side q pitch tas front climb height phase freq rud left right'.split()


def curve(y):
    """FRD angular rates and attitude, world up displacement, radians for phase."""
    p=y[:,9]
    integ=np.degrees(cumulative_trapezoid(p,dx=1/480,initial=0))
    d=y-y[0]
    return np.c_[p,d[:,9],integ,d[:,6],d[:,6]-integ,-d[:,11],-d[:,8],-d[:,17],-d[:,13],
                 -d[:,10],d[:,16],d[:,15],d[:,12],d[:,5],d[:,2],np.unwrap(y[:,-1])-y[0,-1],d[:,26],d[:,29:32]]


def contrasts(x):
    for i,name in enumerate('fsdr'):
        a,b=x[2*i+1:2*i+3]
        yield name,'odd',(a-b)/2
        yield name,'even',(a+b)/2-x[0]
    for i in range(4):
        yield channels[9+i],'interaction',x[9+i]-x[1+i//2]-x[3+i%2]+x[0]


def pulse():
    z=dict(np.load(root/'pulse/flight.npz'))
    assert z['request'].shape[1]==104 and not any(z[k].any() for k in ['clipped','wind','flags'])
    rows=[]; peaks=[]; info=[]; noise=[]
    for group in range(8):
        a=group*13
        g=[8.7,9.25][group//4]
        start=z['starts'][a]*8
        tag=dict(V=g,quarter=group%4)
        ids=range(a,a+13)
        curves=[]; times=[]
        for i in ids:
            y=state(z,i)[start:start+577]
            assert len(y)==577
            curves.append(curve(y))
            t=sections(y[:,-1])[1:4]
            times.append(np.r_[48,96,240,480,t])
            u=z['request'][start:start+576,i]-z['request'][start:start+576,a]
            name=channels[i-a]
            du=np.zeros(4)
            if i-a in range(1,9): du['fsdr'.index(name[0])]=1 if name[1]=='+' else -1
            if i-a>=9: du[:2]=[1 if v=='+' else -1 for v in name]
            np.testing.assert_allclose(u[:96],np.tile(du*[.1,*np.radians([1]*3)],(96,1)),atol=3e-7)
            assert not u[96:].any()
            info.append(dict(**tag,channel=name,start=start/480,phase=y[0,-1],err=y[0,-1]-(group%4)*np.pi/2,
                             margin=LIM-abs(y[:,29:32]).max(),limited=z['limited'][start:start+576,i].sum(),
                             **dict(zip(['rud','left','right','freq'],y[96,[29,30,31,26]]))))
        gaps={k:np.ptp(z[k][start,ids],axis=0).max() for k in ['position','velocity','quat','omega','joint','joint_velocity','history','phase','frequency']}
        hold=np.stack([curve(state(z,j)[start:start+577]) for j in range(group//4*52,group//4*52+52,13)])
        noise.append(dict(**tag,**{'init_'+k:v for k,v in gaps.items()},**dict(zip(metrics,np.ptp(hold,axis=0).max(0)))))
        for j,h in enumerate(['100','200','500','1000','b1','b2','b3']):
            x=np.array([point(c,t[j]) for c,t in zip(curves,times)])
            for name,typ,v in [*zip(channels,['raw']*13,x),*zip(channels[1:],['paired']*12,x[1:]-x[0]),*contrasts(x)]:
                rows.append(dict(**tag,h=h,channel=name,kind=typ,time=times[channels.index(name)][j]/480 if typ in ('raw','paired') else np.nan,**dict(zip(metrics,v))))
        for name,typ,c in contrasts(np.array(curves)):
            if typ!='odd': continue
            for k,m in enumerate(metrics):
                v=c[:,k]; j=abs(v).argmax()
                peaks.append(dict(**tag,channel=name,metric=m,peak=v[j],time=j/480,postMin=v[96:].min(),postMax=v[96:].max(),end=v[-1]))
    data=pd.DataFrame(rows)
    ranges=[]
    for (g,h,c,kind),part in data[data.kind.isin(['odd','even','interaction'])].groupby(['V','h','channel','kind']):
        ranges.append(dict(V=g,h=h,channel=c,kind=kind,**{m+suffix:f(part[m]) for m in metrics for suffix,f in [('Min',min),('Max',max)]}))
    save(ranges,'ranges')
    save(rows,'pulse');save(peaks,'peaks');save(info,'inputs');save(noise,'noise')


if __name__=='__main__':
    if sys.argv[1]=='pulse': pulse()
    else: check(sys.argv[1])
