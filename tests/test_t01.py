"""Synthetic offline checks. No flight samples or Kit imports."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/flapping_px4"))
from t01 import moments, motion
from t01_contract import (
    D, DAYS, at_point, classify, decode, disjoint, frd, history, index, mix, partition, tick_us, verify,
)


def row(day, split="train", segment=1):
    h = "ab"*32
    return dict(sha256=h, flight_id=f"{h}:{segment}", flight_date=f"2026-09-{day}", split=split)


def test_identity_and_review(tmp_path):
    assert {d for d in DAYS if DAYS[d] == "review"} == {"2026-09-27", "2026-09-29"}
    assert list(partition([row(27), row(27, segment=2)]).values()) == ["review"]*2
    for other in (row(27), row(28, segment=2), row(27, "val"), row(29)):
        with pytest.raises(ValueError):
            partition([row(27), other])
    with pytest.raises(ValueError):
        partition([row(13), dict(row(13, segment=2), sha256="ab"*5+"cd"*27)])
    file = tmp_path / "wrong"
    file.write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        verify(file, None, None, [])


@pytest.mark.parametrize("axis,angle", [("x", 0), ("x", .3), ("y", -.3), ("z", .3), ("z", -.3)])
def test_axes(axis, angle):
    raw = Rotation.from_euler(axis, angle).as_matrix()
    expected = Rotation.from_euler(axis, angle if axis == "x" else -angle).as_matrix()
    np.testing.assert_allclose(frd(raw), expected)
    np.testing.assert_allclose(frd(frd(raw)), raw)
    np.testing.assert_equal(D @ [1, 2, 3], [1, -2, -3])


def test_arm_si():
    v, a = at_point(np.zeros(3), np.zeros(3), [0, 0, 2], [0, 0, 3], [.1, 0, 0])
    np.testing.assert_allclose(v, [0, .2, 0])
    np.testing.assert_allclose(a, [-.4, .3, 0])


@pytest.mark.parametrize("l,r,c,u", [(1, 0, .5, -.5), (0, 1, .5, .5), (1, 1, 1, 0), (-1, 1, 0, 1)])
def test_signs(l, r, c, u):
    assert mix(l, r) == (c, u)
    assert mix(l, r, True) == (c, -u)
    for rud in (-.1, .1):
        np.testing.assert_allclose(decode(3.6, *mix(.2*l, .1*r, True), rud), [3.6, rud, .2*l, .1*r])


def test_native_time():
    assert [tick_us(t, 100) for t in [100, 101, 16766, 16767, 50100]] == [0, 1, 1, 2, 3]
    assert history([7, 13], [8, 9], 12) == (8, 5)
    with pytest.raises(ValueError):
        history([7, 13], [8, 9], 6)
    data = classify([0, 200000, 500000], [[0]*4, [.1, 0, 0, 0], [1]*4], 0, 500000)
    assert data["labels"] == ["motor+"]
    assert data["sustained_us"][0] == 300000
    assert data["rms"][0] == pytest.approx(.1*np.sqrt(.6))


def test_joint_and_reverse():
    x = classify([0, 1], [[0]*4, [0, -.2, .2, -.1]], 0, 500000)
    assert x["labels"] == ["dr+-"]
    x = classify([0, 1, 200000], [[0]*4, [0, .2, -.2, 0], [0, -.2, .2, 0]], 0, 500000)
    assert "diff_reverse" in x["labels"]


def test_future_motion_and_dedup():
    assert list(disjoint([(0, 500000), (999999, 1200000), (1000000, 1500000)])) == [
        (0, 500000), (1000000, 1500000)]
    quality = {500000: True, 600000: False}

    def run(future):
        rows = index(quality, [0, 510000], [[0]*4, [0, -.2, .2, 0]],
                     [499000, 510000], [3, future], quality, 500000)
        return [(t, end, x, age, action["labels"], valid) for t, end, x, age, action, valid in rows]

    assert run(1) == run(np.nan) == run(-999) == [(500000, 1000000, 3, 1000, ["diff+"], True)]


@pytest.mark.parametrize("candidate", [False, True])
def test_kinematic_units(candidate):
    t, dt = .027, 1e-5
    def beta(time):
        return motion(2*np.pi*(3*time+time**2), candidate)
    b, v, a = beta(t)
    second = (beta(t+dt)[0]-2*b+beta(t-dt)[0])/dt**2
    assert second == pytest.approx(a*(2*np.pi*(3+2*t))**2 + v*4*np.pi, rel=1e-6)
    np.testing.assert_allclose(moments(np.array([0., 2.]), np.array([3.]), np.array([3.])), [6, 8])


def test_bridge_summary(tmp_path):
    from t01 import bridge
    import pandas as pd

    bridge(tmp_path)
    table = pd.read_csv(tmp_path / "bridge.csv")
    assert list(table.beats) == [9, 4, 8]
    assert table.seconds.sum() == pytest.approx(5.783238)
    assert table.end_us.iloc[0] == table.start_us.iloc[1]


def test_empty_background_and_short_support():
    # A missing longer observation must not consume a shorter valid window.
    raw = [[0]*4, [0, .2, 0, 0]]
    assert classify([0, 500000], raw, 0, 500000)["labels"] == ["small"]
    assert "left_only" in classify([0, 500000], raw, 0, 1000000)["labels"]
    assert len(list(disjoint([(0, 100000), (600000, 700000)]))) == 2


def test_summary_isolation():
    from t01 import C0
    import pandas as pd

    f = pd.read_csv(C0 / "train/flights.csv")
    assert f.groupby(f.flight.str.split("-").str[0]).date.nunique().max() == 1
    assert set(f.date.map(DAYS)) == {"dev", "review"}
    assert set(pd.read_csv(C0 / "near_level.csv").date.map(DAYS)) == {"dev"}
