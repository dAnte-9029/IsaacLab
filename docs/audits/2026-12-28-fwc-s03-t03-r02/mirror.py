import json
from pathlib import Path
import numpy as np
from c1c import setup

R = Path(__file__).resolve().parent
OLD = R.with_name(R.name[:-4])
OUT = Path('logs/fwc_r02')
C1 = Path('logs/c1c_1224')


def mirror(u):
    g = u.copy()
    g[..., 1:] *= -1
    return g


def initial(speed, mode):
    x = setup(speed, mode)
    x[:, 10:] *= -1
    spec = json.loads((OLD/f'{speed}.json').read_text())
    assert spec['version'] == 'G'
    np.testing.assert_array_equal(x[0], spec['x'])
    return x


def test_samples():
    for speed in (8.7, 9.25):
        for mode in ('base','ramp','final'):
            initial(speed, mode)
            u = np.load(C1/f'{speed}-{mode}/run.npz')['request'][::8]
            g = mirror(u)
            assert u[...,3].all()
            np.testing.assert_array_equal(mirror(g), u)
            for sign in (1,-1):
                np.testing.assert_array_equal(g[...,1]+sign*g[...,2], -(u[...,1]+sign*u[...,2]))
            np.testing.assert_array_equal(g[...,3], -u[...,3])
            np.testing.assert_array_equal(g[...,0], u[...,0])
