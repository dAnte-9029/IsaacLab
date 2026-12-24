import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/flapping_px4"))
from c1b2 import Cascade, initial
from c1b2_analyze import recovery


@pytest.mark.parametrize("speed", [8.7, 9.25])
def test_injection(speed):
    x, offset = initial(speed)
    body = Rotation.from_euler("xyz", x[:,3:6], degrees=True).inv().apply(x[:,:3])
    np.testing.assert_allclose(body[3:]-body[0], [[0,.1,0],[0,-.1,0]]+[[0,0,0]]*4, atol=1e-12)
    np.testing.assert_allclose(x[5:7,5]-x[0,5],[2,-2])
    np.testing.assert_array_equal(offset,[0]*7+[.5,-.5])
    np.testing.assert_array_equal(x[7:], np.tile(x[0],(2,1)))


@pytest.mark.parametrize("mode,expected", [("inner",0.), ("heading",-.0065), ("line",.008)])
def test_cascade(mode, expected):
    law = Cascade(mode, 10, 4, .02)
    z = dict(euler=np.array([[.02,0,-.01]]), omega=np.zeros((1,3)),
             velocity=np.array([[10.,0,0]]), position=np.array([[0,.5,20]]))
    for _ in range(14):
        np.testing.assert_array_equal(law.step(z), [[0],[0]])
    np.testing.assert_allclose(law.step(z), [[1.6*expected],[expected]], atol=1e-12)
    z["position"][0,1] = 100.
    for _ in range(15):
        _, bank = law.step(z)
    if mode == "line":
        np.testing.assert_allclose(bank, np.radians(3))


def test_joint_recovery():
    t = np.arange(30)*.25
    z = np.zeros((30,3))
    z[8,2] = .21
    assert recovery(t,z) == 2.25
    z[9,0] = -.11
    assert np.isnan(recovery(t,z))


def test_reference_only_first_window(tmp_path):
    from c1b2 import reference

    path = tmp_path / "baseline870"
    path.mkdir()
    euler = np.full((100,1,3), 999.)
    euler[:25:8,0,0] = [1.,2.,3.,4.]
    np.savez(path/"run_8.7.npz", phase=[[0.]], frequency=[[60/3.5]], euler=euler)
    assert reference(tmp_path,8.7,60/3.5) == pytest.approx(9.5/3.5)
