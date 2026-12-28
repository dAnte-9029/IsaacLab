import numpy as np
import pandas as pd
from c1a_math import KEYS, LIMIT, RES, sections, point, average, residuals
from c1a_analyze import state, LIM
from mirror import OUT, R

names = ['threeA','natA','natA_high_M','natA_high_S']
forces = ['Fx','Fz','My']


def seeds():
    def read(path, keys):
        return pd.read_csv('logs/'+path, float_precision='round_trip').set_index('name').loc[keys]
    free = read('t03_r01/check/main.csv', names[:2])
    high = read('t04_r01/shoot/solutions.csv', names[2:])
    assert (high['T']==10.15168).all() and high.My.iloc[1]==0
    assert (high.Fz<0).all() and abs(high.s.iloc[0]-free.s.iloc[1])<1e-7
    frame = pd.concat([free, high, high])
    assert (frame.V==8.710124).all() and (frame.f==3.601909).all()
    x = frame[KEYS].to_numpy(float)
    x[:,10:] *= -1
    ext = np.zeros((6,3))
    ext[2:4] = high[forces]
    return x, ext


def analyze():
    path = OUT/'support'
    assert (path/'DONE').read_text()=='G actual_joint_position'
    assert max(np.loadtxt(path/'errors')) < 1e-5
    z = dict(np.load(path/'run.npz'))
    assert not any(z[k].any() for k in ('wind','clipped','flags','limited'))
    x,ext = seeds()
    for key in ('position','velocity','quat','omega','joint','joint_velocity','phase','frequency','history'):
        np.testing.assert_allclose(z[key][0,2:4],z[key][0,4:],atol=3e-6,rtol=0)
    rows,summary,delta = [],[],[]
    for i,name in enumerate(names+['M_off','S_off']):
        y = state(z,i)
        s,d,rud = x[i,10:]
        np.testing.assert_allclose(y[0,29:32],[rud,s+d,s-d],atol=1e-4)
        edges = sections(y[:,-1])[:4]
        res = residuals(z,i,8.710124,3)
        for j,(a,b) in enumerate(zip(edges,edges[1:])):
            avg = average(y,a,b)
            diff = point(y,b)-point(y,a)
            mech = max(abs(diff[26:34]/[.01,.1,.1,.2,.2,.2,.05,.05]))
            ratio = abs(res[j]/LIMIT)
            rows.append(dict(name=name,beat=j+1,end=b/480,theta=avg[16],beta=-avg[18],
                             error=avg[16]-10.15168 if i>=2 else np.nan,
                             mech=mech,peak=max(ratio),worst=RES[ratio.argmax()],
                             **dict(zip(RES,res[j]*[1,-1,1,1,-1,-1,1,-1,-1,-1,1,1])),
                             **dict(zip('df wl wr dr dl dtail dwl dwr'.split(),diff[26:34]))))
        last = pd.DataFrame(rows[-3:])
        margin = LIM-abs(y[:,29:32]).max()
        hist = abs(z['history'][:,i]-z['history'][0,i]).max()
        freq = max(abs(y[:,26]-3.601909))
        ok = (last.peak.max()<=1 and last.mech.max()<=1 and margin>0 and hist<=1e-6 and
              freq<=1e-5 and (i<2 or last.error.abs().max()<=.03))
        summary.append(dict(name=name,s=s,d=d,rud=rud,**dict(zip(forces,ext[i])),
                            theta1=last.theta.iloc[0],theta=last.theta.mean(),peak=last.peak.max(),
                            mech=last.mech.max(),margin=margin,hist=hist,freqErr=freq,passed=ok))
        if i>=4:
            base = state(z,i-2)
            for j,t in enumerate([1,*edges[1:]]):
                gap = point(y-base,t)
                delta.append(dict(branch=name,beat=j,time=t/480,phase=point(
                    np.unwrap(y[:,-1])-np.unwrap(base[:,-1]),t),tas=gap[15],
                    **dict(zip('x right h vx vright vz roll theta heading p q r'.split(),
                               gap[:12]*[1,-1,1,1,-1,1,1,-1,-1,1,-1,-1]))))
    for key,data in [('branches',summary),('residuals',rows),('release',delta)]:
        pd.DataFrame(data).to_csv(R/(key+'.csv'),index=False,float_format='%.10g')
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':
    analyze()
