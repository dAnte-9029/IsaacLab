"""C1C geometry, clocks, replay equivalence and scoring."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/flapping_px4"))
from c1a_math import command
from c1b3 import Joint
from c1c import Guidance, setup, reference, cross, wrap, BANK
from c1c_analyze import EVENTS, assess, censor


def test_geometry_and_schedule():
    for v in (8.7, 9.25):
        assert reference(v,"ramp",299)[1:3] == (20,20)
        assert reference(v,"ramp",300)[1:3] == (22,20)
        assert reference(v,"ramp",360)[2] == 20.35
        assert reference(v,"ramp",643)[2] == 22
        assert reference(v,"step",300)[2] == 22
        np.testing.assert_equal(reference(v,"final",299)[0],np.zeros(2))
        angle,_,_,limit = reference(v,"final",300)
        assert limit==BANK and reference(v,"small",300)[3]==3
        np.testing.assert_allclose(cross(7.6*v+10*np.cos(angle),10*np.sin(angle),angle,v),0,atol=1e-12)
        np.testing.assert_allclose(cross(5*v,0,angle,v),[1.3*v,-1.3*v])
        np.testing.assert_allclose(np.degrees(wrap(np.radians([358,-358]))),[-2,2])


def test_past_only_and_transfer():
    for v in (8.7,9.25):
        rows = setup(v,"final")
        trim = command(rows).astype("f")
        law, old = Guidance(v,trim), Joint(v,trim)
        data = [dict(phase=np.full(2,(2*np.pi*v0*rows[0,9]/480)%(2*np.pi)),
                     euler=np.zeros((2,3)),omega=np.zeros((2,3)),
                     velocity=np.tile([v,0,0],(2,1)),position=np.tile([5*v,0,20],(2,1)))
                for v0 in range(161)]
        for n in range(281,301):
            j = (n-280)*8
            samples = data[j-7:j+1]
            u, raw = law.control(samples,"final",n)
            if n<300:
                np.testing.assert_array_equal(u,old.step(samples,np.tile([v,20],(2,1))))
            else:
                np.testing.assert_allclose(raw[:,4],[-BANK,BANK])
                assert u[0,2]<trim[0,2]<u[1,2]
                np.testing.assert_array_equal(u[:,3],trim[:,3])
        np.testing.assert_equal(law.buffer[-1]["phase"],data[-1]["phase"])


def test_failure_boundary():
    flags = np.zeros((9600,len(EVENTS)),bool)
    flags[2400,EVENTS.index("height")] = True
    flags[2500,EVENTS.index("cross_track")] = True
    flags[2501,EVENTS.index("contact")] = True
    flags[2502,EVENTS.index("nonfinite")] = True
    assert censor(flags,False)==(2400,"height")
    assert censor(flags,True)==(2501,"contact")
    flags[2399,EVENTS.index("ground")] = True
    assert censor(flags,True)==(2399,"ground")


def test_whole_tail():
    a = pd.DataFrame(dict(start=[16.9,17,17.3],t=[17,17.3,17.6],eh=[2,.5,0],
                          vz=.2,roll=5,psi=0.,chi=0,cross=0,tas=8.7,rate=0))
    assert assess(a,8.7,False,True)["passed"]
    assert not assess(a,8.7,False,False)["passed"]
    a.loc[1,"psi"] = 5.01
    assert not assess(a,8.7,True,True)["gate"]
    a.loc[1,["psi","tas"]] = [5,7]
    s = assess(a,8.7,True,True)
    assert s["gate"] and not s["tas_ok"] and not s["passed"]


def test_open_and_variable_phase_window():
    v = 8.7
    trim = command(setup(v,"base")).astype("f")
    law = Guidance(v,trim)
    t = np.arange(181)/480
    phase = (3.3*t+.5*t*t)*2*np.pi
    samples = [dict(phase=np.array([p%(2*np.pi)]), euler=np.zeros((1,3)),
                    omega=np.zeros((1,3)), velocity=np.array([[v+s,0,0]]),
                    position=np.array([[v*s,0,20]])) for p,s in zip(phase,t)]
    u, raw = law.control(samples,"base",23)
    left = np.interp(phase[-1]-2*np.pi,phase,t)
    np.testing.assert_allclose(raw[0,0],-.4*(left+t[-1])/2,atol=1e-12)
    np.testing.assert_array_equal(Guidance(v,trim).control(samples,"open",23)[0],trim)
    assert u[0,0]<trim[0,0]
