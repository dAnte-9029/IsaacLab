import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/flapping_px4"))
from c1b_control import Feedback
from c1b_analyze import recovered, summarize


@pytest.mark.parametrize("hz", [3.602483823, 3.762430071])
def test_causal_start_and_mixing_inputs(hz):
    trim = .004
    fb = Feedback("diff", hz, trim)
    coord = Feedback("coord", hz, trim)
    euler = np.array([[trim + np.deg2rad(.057) + .01, -.15, 0]])
    omega = np.array([[.02, 0, .03]])
    for _ in range(int(np.ceil(60/hz))-1):
        for c in (fb, coord):
            np.testing.assert_array_equal(c(euler, omega), np.zeros((1,2)))
    yaw = .03*np.cos(euler[0,0])/np.cos(-.15)
    d = -.016 - .2*(.02 + np.sin(-.15)*yaw)
    np.testing.assert_allclose(fb(euler,omega), [[d,0.]])
    np.testing.assert_allclose(coord(euler,omega), [[d,-.35*yaw]])


def test_flapping_rejection():
    f = 3.60248
    c = Feedback("coord", f, 0.)
    commands = [c(np.zeros((1,3)), np.array([[0,0,np.sin(2*np.pi*f*n/60)]]))[0,1]
                for n in range(120)]
    assert max(map(abs,commands)) < .002


def test_recovery_requires_sustained_joint_decay():
    d = np.zeros((10,7))
    t = np.arange(1,11)*.25
    d[:,5:] = 2.
    d[4,3] = -.031
    assert recovered(d,t) == 1.5
    d[5,2] = .12
    assert np.isnan(summarize(d,t,{},"valid")["recovery"])
