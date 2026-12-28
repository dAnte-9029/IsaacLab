"""Deterministic API tests using a synthetic interval, no simulator launch."""
from types import SimpleNamespace
from pathlib import Path
import json
import numpy as np
import torch
from c0_native import REASONS
from interface import Batch,Sensor,KEYS
from examples import independent,spc


def sample(j):
    s = {k:np.zeros((1,3)) for k in KEYS}
    s['phase'] = np.array([2*np.pi*3.6*j/480])
    s['velocity'][0,0] = 8.7
    s['position'][0,2] = 20
    return s


def interval(u):
    for j in range(8):
        flags = np.zeros((1,len(REASONS)),bool)
        flags[0,0] = j==7 and len(batch.queues[0])==26
        yield dict(flags=flags),sample(8*(len(batch.queues[0])-1)+j+1)


def reject(error,call):
    try:
        call()
    except error:
        return
    raise AssertionError('expected rejection')


def evidence():
    for name in ('prefix1','prefix2','repair2'):
        data = json.loads(Path(__file__).with_name(name+'.json').read_text())
        if name.startswith('prefix'):
            for k in ('archive','repeat','repeat_archive'):
                assert all(x['fields']==33 and not x['nonzero'] for x in data[k])
            assert all(data['force'][:2])
        if name=='repair2':
            assert all(data['force']) and not data['reset_memory']
            assert [data[k][0] for k in ('received','target','joint')]==[60,480,481]
            for k in 'same_before neighbor_action neighbor_reset local_reset history0 history1 queue0 queue1'.split():
                assert not data[k]['nonzero']


if __name__=='__main__':
    evidence()
    sensor = Sensor(8.7,'base',0)
    batch = Batch.__new__(Batch)
    batch.size,batch.m,batch.closed = 1,'base',False
    batch.sensors,batch.queues,batch.trim = [sensor],[[]],sensor.trim[None]
    batch.reasons,batch.last_valid = [None],[None]
    batch.views = [sensor.publish([sample(0)],0)]
    batch.sim = SimpleNamespace(_interval=interval,freq=dict(minimum_frequency_hz=0,maximum_frequency_hz=5),
        tail=dict(lower_limit_rad=torch.full((3,),-.7105),upper_limit_rad=torch.full((3,),.7105)))
    for bad in ([1,2],[[np.nan,0,0,0]],[[6,0,0,0]],[[3,.5,-.3,0]],[[3,0,0,.8]]):
        reject(ValueError,lambda:batch.step(bad))
    assert not batch.queues[0]
    u = independent(batch.observe()[0],sensor.trim)
    u[3] += .001
    for n in range(26):
        o = batch.observe()[0]
        assert o.n==n and batch.observe()[0] is o
        if o.valid:
            assert spc(o,sensor.trim)[3]!=u[3]
        views,reasons = batch.step([u])
        if n==0 or n==24:
            np.testing.assert_array_equal(batch.trace[1][0],sensor.trim if n==0 else u)
    assert reasons==('ground',) and views[0]==batch.last_valid[0]==o
    reject(RuntimeError,lambda:batch.step([u]))
    print('API and saved evidence OK')
