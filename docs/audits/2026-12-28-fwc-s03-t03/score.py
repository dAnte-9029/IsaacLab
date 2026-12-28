from c1a_math import *
from c1a_analyze import state,score,cols,NAMES,EVENTS
import pandas as pd

T = Path(__file__).resolve().parent
local = T/'local/run'
speeds = ['8.7','9.25']


def save(rows,name):
    pd.DataFrame(rows).to_csv(T/(name+'.csv'),index=False,float_format='%.10g')


def read(name):
    folder = local/name
    assert (folder/'version').read_text()=='G'
    z = dict(np.load(folder/'flight.npz'))
    assert not z['wind'].any() and not z['clipped'].any()
    assert len(z['phase'])==len(z['flags'])+1
    return z


def compare(v,z,y,edges,rows,layout):

    old = dict(np.load(ROOT/f'logs/c1a_1222/{layout}/run_{v}.npz'))
    c = state(old,0)
    c[:,29:32] *= -1
    c[:,34:37] *= -1
    ce = sections(old['phase'][:,0])
    for mode,a,b in [('time',y,c),('phase',np.array([point(y,i) for i in edges]),np.array([point(c,i) for i in ce]))]:
        diff = a-b
        diff[:,[1,4,7,8,10,11,13,14,17,18,21,24]] *= -1
        for k in ([0,1,8,96,round(edges[3]),480,4800] if mode=='time' else range(len(edges))):
            rows.append(dict(V=v,layout=layout,mode=mode,index=k,**cols('',diff[k])))
        rows.append(dict(V=v,layout=layout,mode=mode,index='peak',**cols('',abs(diff).max(0))))
        if mode=='time':
            rows.append(dict(V=v,layout=layout,mode=mode,index='first',**cols('',[next(iter(np.flatnonzero(x)),-1) for x in diff.T])))
    for k in ['parts','total']:
        d = abs(z[k][:,0]-old[k][:,0]).reshape(4800,-1).max(1)
        print(k,'first',next(iter(np.flatnonzero(d)),-1),'initial',d[:2])


def analyze(v,beats,gaps):
    z = read(v)
    y = state(z,0)
    goal = float(v)
    flags = z['flags'][:,0]
    stop = first(flags)
    valid = stop-1 if stop else len(flags)
    assert len(y)==4801 and (z['request']==z['request'][0]).all()
    edges = sections(z['phase'][:,0])
    for layout in ("solo","trial"+str(round(goal*100))):
        compare(v,z,y,edges,gaps,layout)
    x = np.array(json.loads((T.parent/f'2026-12-22-c1a/{v}.json').read_text())['x'])
    x[10:] *= -1
    init = dict(np.load(local/v/'init.npz'))
    spec = dict(version='G',x=x,order=KEYS,command=command(x),phase=0,
                start={k:z[k][0,0] for k in 'position velocity quat omega joint joint_velocity history phase frequency governed throttle accel target decoded'.split()},
                memory={k:u[0] for k,u in init.items()})
    (T/f'{v}.json').write_text(json.dumps(spec,indent=2,default=lambda u:u.tolist())+'\n')
    segment = []
    for j,(l,h) in enumerate(zip(edges,edges[1:]),1):
        b = point(y,h)
        d = b-point(y,l)
        avg = average(y,l,h)
        res = np.r_[d[3:12],d[1:3],avg[15]-goal]
        mech = max(abs(d[26:34])/[.01,.1,.1,.2,.2,.2,.05,.05])
        ratio = max(abs(res/LIMIT))
        segment.append(dict(t=h/480,closed=max(ratio,mech)<=1 and h<=valid,**cols('end_',b),**cols('avg_',avg)))
        res[[1,4,5,7,8,9]] *= -1
        beats.append(dict(V=v,beat=j,t=h/480,**cols('',res,RES),**cols('',d[26:39],NAMES[26:39]),
                          ratio=ratio,mechanical=mech,closed=segment[-1]['closed']))
    result = score(pd.DataFrame(segment),y,goal,stop)
    for k in ['last_yaw_rate','yaw_change','beta']:
        result[k] *= -1
    result.update(V=v,valid=valid/480,reason=','.join(np.array(EVENTS)[flags[valid]]) if stop else 'none',
                  core=max(r['ratio'] for r in beats[-len(segment):][:3]),
                  mechanism=max(r['mechanical'] for r in beats[-len(segment):][:3]),
                  history=abs(z['history']-z['history'][0]).max(),accel=abs(z['accel']).max(),
                  limited=z['limited'].sum())
    print(result)
    return result


if __name__=='__main__':
    beats,gaps = [],[]
    rows = [analyze(v,beats,gaps) for v in speeds if (local/v/'version').exists()]
    save(rows,'scores')
    save(beats,'beats')
    save(gaps,'gaps')
    if len(rows)==2:
        eligible = [r['V'] for r in rows if r['closure'] and r['hold'] and r['safety']]
        (T/'local/eligible.json').write_text(json.dumps(eligible))
