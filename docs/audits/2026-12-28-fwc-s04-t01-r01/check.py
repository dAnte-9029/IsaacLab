"""Independent same-time checks, instantaneous vs beat-mean sink, actual B only."""
import numpy as np
import pandas as pd
from detail import load,save
from qualify import c,OUT,JOBS
from replay import recent,units,dispatch
from summarize import runs


def check():
    motion,conditions,clock,events = [],[],[],[]
    for v,mode in JOBS:
        data = c.read(OUT/f'{v}-{mode}')
        for i,case in enumerate(c.CASES[mode]):
            name = f'{v}-{case}'
            z = load(name)
            q = z['q']
            end = len(q)//60
            t = np.arange(8*len(q))/480
            req = units(data['request'][:,i])
            np.testing.assert_array_equal(req,z['B_u'].repeat(8,axis=0))
            assert abs(z['air_obs']-z['V10_obs']).max()<2e-6
            np.testing.assert_array_equal(z['P_win'][:,2],(q>=z['hall'][1]))
            for k in ('C','Ch'):
                msg,j,step,native = dispatch(end,k=='Ch')
                for suffix,effect in [('',step/480),('msg',msg),('native',native/480)]:
                    u = z[k+suffix]
                    # Include boundaries of both streams, exclude pre-publication trim.
                    idx = recent(effect,u[:,0])
                    ok = idx>=0
                    np.testing.assert_array_equal(u[ok,2:5],z['B_u'][j[idx[ok]],:3])
                    assert (q[j]<=msg+1e-12).all() and (effect>=msg-1e-12).all()
                    use = effect<end
                    clock.append(dict(case=name,branch=k+suffix,consumed=sum(use),
                        skip=len(q)-sum(use),lastExcluded=sum(~use),
                        oldest=max(np.minimum(np.r_[effect[1:],end],end)-q[j]),
                        ageAtReceive=max((effect-q[j])[use]),startWait=effect[j>=300][0]-5))
            y = c.state(data,i)
            angles = np.degrees(data['joint'][:,i,2:].astype(float))
            actual = np.c_[data['frequency'][:,i],angles[:,1:].mean(1),
                           (angles[:,1]-angles[:,2])/2]
            start = 0 if mode=='base' else 2400
            for col,ch in enumerate('fsd'):
                tv = lambda x:abs(np.diff(x[start:])).sum()
                motion.append(dict(case=name,ch=ch,requestTV=tv(req[:,col]),actualTV=tv(actual[:,col]),
                    stepMismatch=max(abs(actual[start:-1,col]-req[start:,col])),
                    postMismatch=max(abs(actual[start+1:,col]-req[start:,col])),
                    clipped=data['clipped'][start:,i].any(1).mean(),limited=data['limited'][start:,i].mean(),
                    rollRoom=35-max(abs(y[:,6])),nearRoom=.05-max((c.LIM-abs(angles[:-1])<=.5).mean(0)),
                    actualRoom=c.LIM-abs(angles).max()))
            if mode!='final':
                continue
            v3 = data['velocity'][:-1,i].astype(float)
            obs = z['B_obs'].repeat(8,axis=0)
            for kind,V,W in [('instant',np.linalg.norm(v3,axis=1),v3[:,2]),('mean',obs[:,3],obs[:,5])]:
                for k in ('J','JC','JCnative','restoreV','restoreS','restoreP','C','V10','S','P','Sh','Ph','Vh','Ch'):
                    u = z[k][recent(z[k][:,0],t),2:5] if k in z else z[k+'_u'].repeat(8,axis=0)[:,:3]
                    mask = (t>=5)&(V>v)&(W<0)
                    need = mask&(req[:,1]-z['trim'][1]>=.025)
                    s = u[:,1]-z['trim'][1]
                    df = u[:,0]-req[:,0]
                    a,b = runs(need&(s<.025)&(df<0),np.r_[t,end])
                    if k=="JC":
                        for l,r in zip(a,b):
                            j = (t>=l)&(t<r)
                            events.append(dict(case=name,kind=kind,start=l,end=r,seconds=r-l,
                                minV=V[j].min(),maxW=W[j].max(),minB=min(req[j,1]-z["trim"][1]),
                                minS=min(s[j]),minDf=df[j].min(),maxDf=df[j].max(),
                                minF=min(u[j,0]-z["trim"][0]),maxF=max(u[j,0]-z["trim"][0])))
                    conditions.append(dict(case=name,kind=kind,branch=k,need=sum(need)/480,
                        weak=sum(need&(s<.025))/480,lost=sum(need&(s<=0))/480,
                        reverse=sum(need&(s<=-.025))/480,weakLower=sum(b-a),
                        first=min(a,default=np.nan),longest=max(b-a,default=0),
                        minS=min(s[need],default=np.nan),lower=sum(need&(df<=-.0075))/480))
    for label,rows in [('executed',motion),('conditions',conditions),('consumption',clock),('episodes',events)]:
        save(pd.DataFrame(rows),label)


if __name__=='__main__':
    check()
