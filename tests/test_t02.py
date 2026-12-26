"""Offline T02 checks. Synthetic inputs except for the opt-in locked index check."""
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/flapping_px4'))
from t02_data import TMP, lock, select
from t02_drive import advance, govern, c1
from t02_prepare import blocks, held, valid, interp
from t02_motion import rollrate
from t01_contract import mix, D


def test_causal_time():
    t = np.array([0, 10, 20, 30])
    u = np.arange(16).reshape(4,4)
    assert held(t,u,np.array([19]))[0,0] == 4
    np.testing.assert_allclose(blocks(t,u,np.array([[0,15,30]]))[0,:,0],[4/3,20/3])
    assert valid(t,[0],[30],10)[0]
    assert not valid(t,[0],[31],10)[0]
    assert not valid(t,[5],[25],10,np.array([False,True,False]))[0]
    with pytest.raises(AssertionError):
        interp(t,t,np.array([-1]))


def test_reference():
    import torch
    base = ROOT/'source/flapping_bot/flapping_bot'
    sys.path.insert(0,str(base/'direct/flapping_bot'))
    from action_contract import apply_frequency_slew_governor
    pkg = ModuleType('t02_reference')
    pkg.__path__ = [str(base/'physics')]
    sys.modules[pkg.__name__] = pkg
    from t02_reference.ideal_inverse_dynamics_phase_drive import (
        IdealInverseDynamicsPhaseDriveConfig, IdealFrequencyPhaseState, step_ideal_frequency_phase)
    f = torch.tensor([3.2,3.5,4.3],dtype=torch.float64)
    request = torch.tensor([4.,3.51,2.],dtype=f.dtype)
    z = apply_frequency_slew_governor(request,previous_frequency_hz=f,policy_step_dt_s=1/60,
                                      maximum_rise_rate_hz_per_s=2,maximum_fall_rate_hz_per_s=2).applied_frequency_hz
    np.testing.assert_allclose(govern(f.numpy(),request.numpy()),z.numpy())
    state = IdealFrequencyPhaseState(f*0,f)
    for _ in range(8):
        state = step_ideal_frequency_phase(state=state,throttle_01=z/5,physics_dt_s=1/480,
                                           config=IdealInverseDynamicsPhaseDriveConfig()).next_state
    freq,turns = advance(f.numpy(),z.numpy(),1/60,.0375)
    np.testing.assert_allclose(state.frequency_hz.numpy(),freq,atol=1e-12)
    np.testing.assert_allclose(state.phase_rad.numpy(),turns*2*np.pi,atol=1e-12)
    m = np.full((1,60),.65)
    m[:,31:] = 1
    a,b = [c1([1,4.3],m,np.array([3.]),np.array([3.2]),h) for h in [True,False]]
    assert np.array_equal(a[0][:,:2],b[0][:,:2]) and a[0][0,-1]!=b[0][0,-1]
    assert b[1].max()<=5


def test_frames():
    assert np.allclose(mix(.2,.6),[.4,.2])
    assert np.allclose(mix(.2,.6,physical=True),[.4,-.2])
    assert np.allclose(D@np.array([1,2,3]),[1,-2,-3])
    w = np.array([[.2,-.4,.7]])
    a = np.array([[.2,.4,-.5]])
    q = Rotation.from_euler('xyz',a)
    after = (q*Rotation.from_rotvec(w*1e-7)).as_euler('xyz')
    np.testing.assert_allclose((after[:,0]-a[:,0])*1e7,rollrate(w,a),atol=1e-7)


@pytest.mark.skipif(not os.getenv('T02_LOCAL'),reason='server cache')
def test_locked():
    _,dev = lock()
    x = pd.read_parquet(TMP/'locked.parquet')
    assert set(x.key)<=dev.keys() and x.available.all() and (x.f0==x.f).all()
    for day in x.date.unique():
        assert day[-2:] not in ('27','29')
        assert set(x.key[x.date!=day]).isdisjoint(x.key[x.date==day])
    for n in [1,2,3]:
        b = pd.read_parquet(TMP/'calibrated.parquet',filters=[('family','==',f'b{n}'),('clock','==','source')])
        assert ((b.cycles-n).abs()<.12*n).all()
    p = pd.read_parquet(TMP/'pairs.parquet')
    for h,g in p.groupby('ms'):
        a = g[g.keepFalse]
        assert len(a)=={500:13,1000:16}[h]
        assert set(select(a,False))==set(a.index)
        assert len(list(select(g,True)))==7
        assert all(dev[i]['flight_date']==dev[j]['flight_date'] and i!=j for i,j in zip(g.a,g.b))
