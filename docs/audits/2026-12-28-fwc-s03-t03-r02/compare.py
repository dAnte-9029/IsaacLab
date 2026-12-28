"""Use C1C scoring in legacy coordinates. Do not align time to recovery."""
import numpy as np
import pandas as pd
import c1c_analyze as c
from mirror import R, C1, OUT, mirror

bands = dict(cross=.018,chi=.030,psi=.090,rate=.12,vz=.040,eh=.10,tas=.040,roll=.50)


def load(folder, job):
    z = c.read(folder/job)
    if folder == OUT:
        assert (folder/job/'DONE').read_text() == 'G actual_joint_position'
        assert (folder/(job+'.exit')).read_text().strip()=='0'
        for key in ('request','target'):
            z[key] = mirror(z[key])
        for key in ('joint','joint_velocity'):
            z[key][:,:,2:] *= -1
    return z


def measure(z,i,angle,v):
    y = c.state(z,i)
    x = c.cross(y[:,0],y[:,1],angle,v)
    x[:2400] = y[:2400,1]
    return dict(cross=x,chi=y[:,17],psi=y[:,8],vz=y[:,5],eh=y[:,2],tas=y[:,15],roll=y[:,6])


def controls(z,i):
    def unpack(f,r,l,h):
        return np.c_[f,np.degrees(np.c_[(l+h)/2,(l-h)/2,r,l,h])]
    u = z['request'][:,i].astype(float)
    f,s,d,r = u.T
    raw = z['raw'][:,i]
    return dict(correction=raw[:,:3].repeat(8,0),request=unpack(f,r,s+d,s-d),
                decoded=unpack(*z['target'][:,i].astype(float).T),
                actual=unpack(z['frequency'][:,i],*z['joint'][:,i,2:].astype(float).T),
                governor=z['governed'][:,i,None])


def switches(z,i):
    f,s,d,line,bank = z['raw'][:,i].T
    result = {}
    for name,b in [('bank',abs(line-bank)>1e-8),('f',abs(f)>=.4),('s',abs(s)>=2)]:
        changes = np.flatnonzero(np.diff(np.r_[False,b].astype(int)))
        result[name] = ' '.join(map(str,changes))
    return result


def peak(row,key,values,times,budget=None):
    x = abs(np.asarray(values))
    row[key] = x.max()
    row[key+'At'] = times[x.argmax()]
    if budget is not None:
        hit = np.flatnonzero(x>budget)
        if len(hit):
            row[key+'Over'] = times[hit[0]]


def run():
    data = {k:[] for k in ('scores','straight','switch','beats','actuators')}
    gaps,actions,timing,steady = [],[],[],[]
    published = pd.read_csv(R.parent/'2026-12-24-c1c/scores.csv').set_index(['speed','case'])
    for v in (8.7,9.25):
        for mode in ('base','ramp','final'):
            job = f'{v}-{mode}'
            g,old = (load(folder,job) for folder in (OUT,C1))
            c.verify(g,v,mode)
            for i,name in enumerate(c.CASES[mode]):
                ident = dict(speed=v,case=name)
                ref = {k:[] for k in data}
                before = c.evaluate(old,v,mode,i,ref)
                check = published.loc[v,name]
                assert before['passed']==check.passed
                for k in ('end','cross_all','roll','ev_peak','first','sustained','strict_since'):
                    if k in before:
                        np.testing.assert_allclose(before[k],check[k],rtol=1e-6,atol=1e-8)
                start = len(data['beats'])
                after = c.evaluate(g,v,mode,i,data)
                data['scores'].append(after)
                a,b = pd.DataFrame(data['beats'][start:]),pd.DataFrame(ref['beats'])
                angle = c.reference(v,mode,300)[0][i]
                if mode!='base':
                    t = dict(**ident)
                    for label,frame,score in [('old',b,before),('G',a,after)]:
                        strict = c.bands(frame,v,angle!=0)[-1]
                        first,last = c.timing(frame,strict)
                        t.update({label+k:value for k,value in dict(first=score['first'],sustained=score['sustained'],
                                 strictFirst=first,strictSince=last,lineSince=c.timing(frame,c.bands(frame,v,angle!=0)[2])[1]).items()})
                    for k in ('first','sustained','strictFirst','strictSince','lineSince'):
                        t['delta'+k] = t['G'+k]-t['old'+k]
                    t['period'] = np.mean(a.t-a.start)
                    timing.append(t)
                for label,frame in [('old',b),('G',a)]:
                    tail = frame[frame.start>=(25 if mode=='base' else 15)]
                    metrics = tail[list(bands)].copy()
                    metrics['tas'] -= v
                    steady.append(dict(**ident,version=label,count=len(tail),
                        **metrics.mean().add_suffix('Mean'),**metrics.abs().max().add_suffix('Max')))
                p,q = (measure(z,i,angle,v) for z in (g,old))
                assert len(a)==len(b)
                for method,left,right,t in [('time',p,q,np.arange(len(p['tas']))/480),
                                             ('beat',a,b,a.t.to_numpy())]:
                    for period,k in [('all',0),('tail',27 if mode=='base' else 17)]:
                        use = t>=k if method=='time' else (a.start.to_numpy()>=k)&(b.start.to_numpy()>=k)
                        row = dict(**ident,method=method,period=period)
                        for key,limit in bands.items():
                            if key in left:
                                peak(row,key,np.asarray(left[key]-right[key])[use],t[use],limit)
                        gaps.append(row)
                ctrl = dict(**ident)
                new,prior = controls(g,i),controls(old,i)
                for layer,x in new.items():
                    for j,channel in enumerate('fsdrLR'[:x.shape[1]]):
                        diff = x[:,j]-prior[layer][:,j]
                        key = layer+'_'+channel
                        budget = dict(s=.025 if angle else .045,f=.0075 if angle else .045,d=.25)
                        peak(ctrl,key,diff,np.arange(len(x))/480,budget.get(channel) if mode!='base' else None)
                        hit = np.flatnonzero(diff)
                        if len(hit):
                            ctrl[key+'First'] = hit[0]/480
                for label,z in [('G',g),('old',old)]:
                    for col,chan in enumerate("fsd"):
                        ctrl[label+"_"+chan+"Peak"] = abs(z["raw"][:,i,col]).max()
                    ctrl.update({label+'_'+k+'Ticks':val for k,val in switches(z,i).items()})
                    for key in ('clipped','limited'):
                        ctrl[label+'_'+key] = int(z[key][:,i].sum())
                actions.append(ctrl)
    for key,rows in dict(scores=data['scores'],straight=data['straight'],actuators=data['actuators'],
                         steady=steady,gaps=gaps,actions=actions,timing=timing).items():
        pd.DataFrame(rows).to_csv(R/(key+'.csv'),index=False,float_format='%.9g')


if __name__=='__main__':
    run()
