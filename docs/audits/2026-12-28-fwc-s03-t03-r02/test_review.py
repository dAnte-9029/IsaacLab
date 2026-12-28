import numpy as np
import pandas as pd
from archive import rates
from mirror import R, OLD, OUT


def test_euler():
    y = np.zeros((1,17))
    y[0,[6,16,9,10,11]] = [30,45,1,-2,-3]
    np.testing.assert_allclose(rates(y),np.degrees([[2+3*np.sqrt(3)/2,1]]))


def test_p_archive():
    prior = pd.read_csv(OLD/'screen.csv')
    for r in pd.read_csv(R/'roll.csv').itertuples():
        model = 'cross' if r.comparison=='mirror' else r.comparison
        key = '+' if r.d==1 else '-'
        hit = prior[(prior.V==r.V)&(prior.step==r.start)&(prior.kind==key)&
                    (prior.model==model)&(prior.h=='peak')]
        np.testing.assert_allclose(abs(r.stepdp),np.degrees(hit.dp.item()),rtol=1e-6)


def test_seeds():
    z = np.load(OUT/'support/run.npz')
    for folder,table,file,names,offset in [
        ('t03_r01/check','main','main',['threeA','natA'],0),
        ('t04_r01/shoot','solutions','check',['natA_high_M','natA_high_S'],2)]:
        path = OUT.parent/folder
        df = pd.read_csv(path/(table+'.csv'))
        with np.load(path/(file+'.npz')) as raw:
            for i,name in enumerate(names):
                j = df[df.name==name].index.item()
                for k in ('position','velocity','quat','omega','phase','joint','joint_velocity',
                          'history','frequency','governed','throttle','accel'):
                    x = raw[k][0,j].copy()
                    if k.startswith('joint'):
                        x[2:] *= -1
                    if k=='history':
                        x.reshape(3,4)[:,1:] *= -1
                    np.testing.assert_allclose(x,z[k][0,offset+i],atol=1e-7,rtol=0)


def test_d1_initial():
    for v in ('8.7','9.25'):
        with np.load(OLD/'local/run'/v/'flight.npz') as raw:
            for mode in ('base','ramp','final'):
                with np.load(OUT/f'{v}-{mode}'/'run.npz') as z:
                    for k in ('position','velocity','quat','omega','joint','joint_velocity',
                              'history','phase','frequency','governed','throttle','accel'):
                        for item in z[k][0]:
                            np.testing.assert_allclose(item,raw[k][0,0],atol=3e-7,rtol=0)


def test_decoded():
    import runpy
    from types import SimpleNamespace
    import torch
    from c0_native import codec
    from c1a_math import REF, ROOT
    from mirror import C1
    ac = SimpleNamespace(**runpy.run_path(str(ROOT/'source/flapping_bot/flapping_bot/direct/flapping_bot/action_contract.py')))
    freq = dict(minimum_frequency_hz=REF['config']['min_flap_hz'],maximum_frequency_hz=REF['config']['max_flap_hz'])
    lo,hi = torch.tensor(REF['old']['tail_limits_rad']).T
    tail = dict(lower_limit_rad=lo,upper_limit_rad=hi)
    for root in (OUT,C1):
        for v in ('8.7','9.25'):
            for mode in ('base','ramp','final'):
                with np.load(root/f'{v}-{mode}'/'run.npz') as z:
                    a,y = codec(torch.tensor(z['request']).reshape(-1,4),freq,tail,ac)
                    np.testing.assert_array_equal(a.numpy(),z['history'][1:,:,:4].reshape(-1,4))
                    np.testing.assert_array_equal(y.numpy(),z['target'].reshape(-1,4))
