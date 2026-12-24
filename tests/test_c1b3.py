"""Focused C1B.3 checks without Isaac Sim."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/flapping_px4"))
from c1b3 import beat, initial, allocate, LIMIT, Joint, targets
from c1b3_analyze import valid, settle, EVENTS
from c1a_math import command


def test_ramp_phase_fraction():
    t = np.arange(193)/480
    turns = 3.4*t + .4*t*t
    phase = (turns % 1)[:,None]*2*np.pi
    assert beat(phase[:120],t[:120,None,None]) is None
    left = np.interp(turns[-1]-1,turns,t)
    np.testing.assert_allclose(beat(phase,t[:,None,None]),(left+t[-1])/2,atol=1e-12)


def test_injection_reference_and_clock():
    for v in [8.7,9.25]:
        names,x,shift = initial(v,"joint")
        tas = np.linalg.norm(x[:,:3],axis=1)
        np.testing.assert_allclose(tas[1:3]-tas[0],[.5,-.5])
        np.testing.assert_allclose(x[1:3,:3]/tas[1:3,None],np.tile(x[0,:3]/tas[0],(2,1)))
        np.testing.assert_array_equal(x[5:7,:3],np.tile(x[0,:3],(2,1)))
        np.testing.assert_allclose(x[5:7,4]-x[0,4],[-2,2])
        np.testing.assert_equal(shift[3:5,1],[.5,-.5])
        np.testing.assert_equal(shift[7:9,0],[.5,-.5])
        for n,on in [(299,0),(300,1),(1019,1),(1020,0)]:
            goal = targets(v,names,n)
            np.testing.assert_equal(goal[:9],np.tile([v,20.],(9,1)))
            np.testing.assert_equal(goal[-4:,0]-v,[.25*on,-.25*on,0,0])


def test_first_window_and_mix():
    _,x,_ = initial(8.7,"joint")
    u = command(x[:1])
    law = Joint(8.7,u)
    def sample(i):
        return dict(phase=np.array([2*np.pi*i*x[0,9]/480]),euler=np.zeros((1,3)),
                    omega=np.zeros((1,3)),position=np.array([[0,0,20]]),velocity=np.array([[9,0,0]]))
    ref = np.array([[8.7,20.]])
    np.testing.assert_array_equal(law.step([sample(i) for i in range(129)],ref),u)
    a = law.step([sample(i) for i in range(129,137)],ref)
    assert a[0,0]<u[0,0] and a[0,1]>u[0,1]
    for d in [-.70,.70]:
        b = allocate(u,10.,-10.,d)[0]
        assert abs(b[1])+abs(b[2])<=LIMIT and b[3]==u[0,3]


def test_censor_and_simultaneous_dwell():
    flags = np.zeros((20,len(EVENTS)),bool)
    flags[7,0] = flags[8,1] = True
    assert valid(flags)==(7,EVENTS[0])
    t = np.arange(11.)
    err = np.zeros((11,3))
    err[4,1] = .11
    assert settle(t,err)==5
    err[5,2] = .051
    assert np.isnan(settle(t,err))
