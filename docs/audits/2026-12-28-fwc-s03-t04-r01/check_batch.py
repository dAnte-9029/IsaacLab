import numpy as np
import pandas as pd
import c1c_analyze as c
from compare import load, OUT, R
from intervene import gain, quantize, Law
from mirror import initial


def checks():
    x = np.array([-.125, -.075, -.025, 0, .025, .075, .125])
    np.testing.assert_array_equal(quantize(x), [-.15,-.10,-.05,0,.05,.10,.15])
    center = np.array([[3.,4.,2.,.3]])
    g = center + [0,.3,-10.4,0]
    for e in (0,.01,-.01):
        np.testing.assert_array_equal(gain(center,center,e),center)
        delta = gain(g,center,e)-center
        np.testing.assert_allclose(delta, [[0,.3-10.4*e,-10.4+.3*e,0]])
        for sign in (1,-1):
            np.testing.assert_allclose(delta[:,1]+sign*delta[:,2],(.3-sign*10.4)*(1+sign*e))
    scores = pd.read_csv(R/'scores.csv').set_index(['speed','case'])
    for v in (8.7,9.25):
        for m in ('final','ramp'):
            z = load(OUT,f'{v}-{m}')
            c.verify(z,v,m)
            law = Law(v,c.command(initial(v,m)).astype('f'),'B')
            for n in range(1200):
                samples = [{k:z[k][j] for k in ('position','velocity','euler','omega','phase')}
                           for j in range(max(0,n*8-7),8*n+1)]
                u, raw, *_ = law.command(samples,m,n)
                np.testing.assert_array_equal(u.astype('f'),z['request'][8*n]*[1,-1,-1,-1])
                np.testing.assert_array_equal(raw,z['raw'][n])
            for i,name in enumerate(c.CASES[m]):
                row = c.evaluate(z,v,m,i,dict(beats=[],switch=[],actuators=[]))
                for k,val in row.items():
                    if k in ('case','speed'):
                        continue
                    ref = scores.loc[(v,name),k]
                    if isinstance(val,str):
                        assert val == ref
                    else:
                        np.testing.assert_allclose(float(val),float(ref),rtol=1e-7,atol=1e-9)
                print(v,name,'verified')


if __name__ == '__main__':
    checks()
