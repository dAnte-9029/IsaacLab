"""Post-flight only, independently check against frozen Guidance."""
from online import *
from c1c import Guidance
from mirror import mirror
import json


def process(job):
    v,m,b = job.split('-')
    v = float(v)
    path = ROOT/job
    assert (ROOT/(job+'.exit')).read_text().strip()=='0'
    assert (path/'DONE').read_text()=='G actual_joint_position'
    force = json.loads((path/'force.json').read_text())
    assert force['version']=='G' and force['source']=='actual_joint_position'
    spec = json.loads((path/'plant.json').read_text())
    assert all(spec['old'][k]==x for k,x in dict(backend='I3D',seed=29,dt=1/480,
                                               decimation=8,twist_deg=35).items())
    z = r.c.read(path)
    ref = r.c.read(r.OUT/f'{v}-{m}')
    for k,x in ref.items():
        assert z[k].shape==x.shape
        if len(x)==len(z['phase']):
            np.testing.assert_array_equal(z[k][0],x[0])
    np.testing.assert_array_equal(z['t'],ref['t'])
    assert not z['wind'].any()
    laws = [Loop(v,m,i,'B') for i in range(len(r.c.CASES[m]))]
    original = Guidance(v,mirror(np.stack([law.trim for law in laws])))
    file = path/'truth.npz'
    if file.exists():
        return
    truth,obs = [],[]
    for n in range(len(z['raw'])):
        samples = [{k:z[k][j] for k in KEYS} for j in range(max(0,n*8-7),n*8+1)]
        rows = [law.step(samples) for law in laws]
        u,_ = original.control(samples,m,n)
        truth.append(mirror(u).astype('f'))
        obs.append(np.stack([row['obs'] for row in rows]))
        np.testing.assert_array_equal(truth[-1],np.stack([row['calc'] for row in rows]))
    np.savez(file,u=truth,obs=obs)


if __name__=='__main__':
    import sys
    assert set(sys.argv[1:]).issubset(GROUPS)
    with r.Pool(4) as pool:
        pool.map(process,sys.argv[1:] or GROUPS)
