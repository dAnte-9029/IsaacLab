"""Gate before shadow replay. Original multi-slot layout, including base."""
from pathlib import Path
from multiprocessing import Pool
import json
import pandas as pd
import numpy as np
import c1c_analyze as c
from mirror import OUT, initial
from intervene import Law

D = Path(__file__).resolve().parent
CACHE = Path('logs/fwc_s04_t01')
JOBS = [(v,m) for v in (8.7,9.25) for m in ('final','ramp','base')]


def gate(job):
    v,m = job
    name = f'{v}-{m}'
    path = OUT/name
    assert (path/'DONE').read_text() == 'G actual_joint_position'
    assert (OUT/(name+'.exit')).read_text().strip() == '0'
    spec = json.loads((path/'plant.json').read_text())
    assert all(spec['old'][k]==x for k,x in dict(backend='I3D',seed=29,dt=1/480,
                                               decimation=8,twist_deg=35).items())
    assert '"tail_aero_deflection_source": "actual_joint_position"' in (path/'plant.json').read_text()
    z = c.read(path)
    rows = initial(v,m)
    trim = c.command(rows).astype('f')
    N = 1800 if m=='base' else 1200
    size = len(rows)
    assert not z['wind'].any()
    for k,x in z.items():
        length = N if k=='raw' else 8*N+int(k not in ('request','target','clipped','flags','limited'))
        assert x.shape[:2]==(length,size) and np.isfinite(x).all(), k
    np.testing.assert_allclose(z['t'].T,np.tile(np.arange(8*N+1)/480,(size,1)),atol=1e-8)
    for key,x in dict(position=[0,0,20],velocity=rows[:,:3],omega=rows[:,6:9],
                      euler=np.radians(rows[:,3:6]),phase=0,joint=trim[:,[3,1,1]]).items():
        if key=='joint':
            x = x.copy()
            x[:,1:] += trim[:,2:3]*[1,-1]
        actual = z[key][0]
        np.testing.assert_allclose(actual[:,2:] if key=='joint' else actual,
                                   np.broadcast_to(x,(size,3)) if key=='position' else x,atol=3e-6,rtol=0)
    law = Law(v,trim,'B')
    obs = []
    for n in range(N):
        samples = [{k:z[k][j] for k in ('phase','euler','omega','velocity','position')}
                   for j in range(max(0,8*n-7),8*n+1)]
        u,raw,o,*_ = law.command(samples,m,n)
        obs.append(o)
        for k,a,b in [('raw',raw,z['raw'][n]),('request',np.repeat(u[None].astype('f'),8,0),
                                               z['request'][8*n:8*n+8])]:
            np.testing.assert_array_equal(a,b,err_msg=f'{name} {k} {n/60}s history {max(0,8*n-199)}:{8*n}')
    f,s,d,r = trim.astype(float).T
    df,ds,dd = z['raw'].transpose(2,0,1)[:3]
    diff = np.clip(d-np.radians(dd),-.7105,.7105)
    room = .7105-abs(diff)
    common = np.clip(s-np.radians(ds.clip(-2,2)),-room,room)
    expected = np.stack([f+df.clip(-.4,.4),common,diff,r+0*df],2)
    np.testing.assert_array_equal(expected.astype('f'),z['request'][::8])
    f,s,d,r = z['request'].transpose(2,0,1)
    err = abs(z['target']-np.stack((f,r,s+d,s-d),2))
    assert err.max()<1e-6
    np.save(CACHE/(name+'.npy'),obs)
    return [dict(job=name,slot=i,case=case,states=N*8+1,intervals=N*8,decisions=N,
                 rawMismatch=0,requestMismatch=0,decodeHz=err[:,i,0].max(),
                 decodeRad=err[:,i,1:].max(),G_actual=True,exit=0,finite=True,initial=True)
            for i,case in enumerate(c.CASES[m])]


if __name__=='__main__':
    with Pool(6) as pool:
        pd.DataFrame(sum(pool.map(gate,JOBS),[])).to_csv(D/'qualification.csv',index=False)
