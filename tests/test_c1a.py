"""Pure routines and independent checks of saved native C1A results."""
from pathlib import Path
import os, sys, json
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/flapping_px4"))
from c1a_math import REF, X0, command, continuous, angles, perturb, first, sections, average, point, xyz, C0


def test_config():
    v, p, f, s, r, d = REF["best"]
    np.testing.assert_allclose(command(X0), [f, *np.deg2rad([s, d, r])])
    assert REF["old"]["decimation"] == 8 and REF["old"]["sections"] == 10 and REF["old"]["twist_deg"] == 35
    np.testing.assert_allclose([X0[0], X0[4]], [v, -p])


def test_sections():
    ph = np.mod(1 + np.arange(50) * 0.3, 2 * np.pi)
    cuts = sections(ph)
    np.testing.assert_allclose(cuts, np.arange(3) * 2 * np.pi / 0.3)
    y = np.arange(50.0)[:, None]
    np.testing.assert_allclose(average(y, *cuts[1:]), cuts[1:].mean())
    assert point(y, 49)[0] == 49


def test_attitude_and_inject():
    q = np.roll(Rotation.from_euler("xyz", [[0, -8, 179], [0, -8, -179]], degrees=True).as_quat(), 1, axis=1)
    q[1] *= -1
    assert continuous(q)[0] @ continuous(q)[1] > 0
    np.testing.assert_allclose(angles(q)[:, 1:], [[-8, 179], [-8, 181]])
    x = X0.copy()
    x[3:6] = [3, -12, 9]
    np.testing.assert_array_equal(perturb(x, roll=-0.5)[:3], x[:3])
    delta = perturb(x, side=0.1)[:3] - x[:3]
    np.testing.assert_allclose(
        Rotation.from_euler("xyz", x[3:6], degrees=True).inv().apply(delta), [0, 0.1, 0], atol=1e-14
    )


def test_first_event():
    flags = np.zeros((80, 7), bool)
    assert first(flags) is None
    flags[15, 2] = flags[39, 4] = True
    assert first(flags) == 16


@pytest.fixture(scope="module")
def root():
    if not os.getenv("C1A_OUT"):
        pytest.skip("set C1A_OUT for integration checks")
    return Path(os.environ["C1A_OUT"])


def test_restart(root):
    d = json.loads((root / "pre/pre.json").read_text())
    for k in ["local", "neighbor"]:
        assert max(d[k].values()) == 0
    a, b = [np.load(root / f"pre/{name}.npz") for name in ["continue", "restarted"]]
    for k in ["episode", "history", "phase", "frequency", "governed", "throttle"]:
        np.testing.assert_array_equal(a[k], b[k])
    assert np.max(abs(a["velocity"] - b["velocity"])) < 0.0002
    assert np.max(abs(a["position"] - b["position"])) < 0.0005
    assert np.max(abs(a["omega"] - b["omega"])) < 0.0002


def test_archive(root):
    z = np.load(root / "pre/c0.npz")
    b = pd.read_csv(C0 / "beats.csv")
    phase = z["phase"][:, 0]
    for k in ["x", "y", "z"]:
        v = np.interp(2 * np.pi * np.arange(1, 9), phase, z["position"][:, 0, "xyz".index(k)])
        np.testing.assert_allclose(v, b["end_" + k][:8], atol=0.0002)
    a = np.load(root / "solo/c0long.npz")
    assert first(a["flags"][:, 0]) == 4392


@pytest.mark.parametrize("goal,tag", [(8.7, "870"), (9.25, "925")])
def test_solution(root, goal, tag):
    spec = json.loads((root / "opt" / f"{goal}.json").read_text())
    x = np.array(spec["x"])
    a = np.load(root / "solo" / f"run_{goal}.npz")
    z = np.load(root / f"trial{tag}" / f"run_{goal}.npz")
    b = np.load(root / f"baseline{tag}" / f"run_{goal}.npz")
    np.testing.assert_allclose(a["request"][0, 0], command(x), atol=5e-7)
    np.testing.assert_allclose(a["velocity"][0, 0], x[:3], atol=1e-6)
    np.testing.assert_allclose(angles(a["quat"][:, 0])[0], x[3:6], atol=1e-5)
    np.testing.assert_allclose(a["omega"][0, 0], x[6:9], atol=1e-6)
    np.testing.assert_allclose(a["bomega"][0, 0, 0], xyz(a["quat"][0, 0]).apply(x[6:9]), atol=1e-6)
    np.testing.assert_allclose(
        a["joint"][0, 0, 2:], np.radians([x[12], x[10] + x[11], x[10] - x[11]]), atol=1e-7
    )
    for k in [
        "position",
        "velocity",
        "joint",
        "joint_velocity",
        "omega",
        "frequency",
        "quat",
        "history",
        "phase",
    ]:
        np.testing.assert_array_equal(z[k][:, :2], b[k][:, :2])
    for j, mul in enumerate([1, -1, 0.5, -0.5]):
        i = j + 2
        np.testing.assert_array_equal(z["velocity"][0, i], b["velocity"][0, i])
        np.testing.assert_allclose(
            angles(z["quat"][:, i])[0] - angles(b["quat"][:, i])[0], [mul * 0.5, 0, 0], atol=2e-6
        )
        i = j + 6
        delta = xyz(b["quat"][0, i]).inv().apply(z["velocity"][0, i] - b["velocity"][0, i])
        np.testing.assert_allclose(delta, [0, 0.1 * mul, 0], atol=1e-6)
    assert not a["flags"].any()
    phase = a["phase"][:, 0]
    tau = np.interp(2 * np.pi * np.arange(4), phase, a["t"][:, 0])
    vel = a["velocity"][:, 0].astype(float)
    for l, h in zip(tau, tau[1:]):
        t = a["t"][:, 0]
        grid = np.r_[l, t[(t > l) & (t < h)], h]
        v = np.interp(grid, t, np.linalg.norm(vel, axis=1))
        assert abs(np.average((v[1:] + v[:-1]) / 2, weights=np.diff(grid)) - goal) < 0.05
        assert abs(np.diff(np.interp([l, h], t, a["position"][:, 0, 1]))[0]) < 0.003
    assert np.max(abs(z["joint"][:, :, 0] + z["joint"][:, :, 1])) < 1e-5
    np.testing.assert_allclose(a["twist"], a["analytic"], atol=1e-6)
    assert np.max(abs(a["position"][:, 0, 1] - b["position"][:, 0, 1])) < 0.01
    stats = pd.read_csv(root / "tables/scores.csv")
    row = stats[(stats.goal == goal) & (stats.case == "solo")].iloc[0]
    assert row.closure and row.hold and row.safety
    np.testing.assert_allclose(row.y_peak, abs(a["position"][:, 0, 1]).max())
    for j in range(10):
        event = first(z["flags"][:, j])
        s = stats[
            (stats.goal == goal)
            & (stats.slot == j)
            & (~stats.case.str.startswith("zero"))
            & (~stats.case.isin(["solo", "C0"]))
        ].iloc[0]
        if event:
            assert abs(event / 480 - s.first_s) < 1e-8
        else:
            assert np.isnan(s.first_s)


def test_observations(root):
    if not (root / "obs/obs.csv").exists():
        pytest.skip("simulation only")
    t = pd.read_csv(root / "obs/obs.csv")
    assert not t.reset.any()
    e = t.query("source=='native' and time=='pub'")
    assert len(e) == 4
    np.testing.assert_allclose(e.error, [0.594, 0.612, 0.274, 0.198], atol=0.00051)
    assert (abs(e.deriv_error) < 0.05).all()


def test_momentum_and_impulses(root):
    b = pd.read_csv(root / "tables/body_momentum.csv")
    f = pd.read_csv(root / "tables/balance.csv")
    for goal in [8.7, 9.25]:
        z = np.load(root / "solo" / f"run_{goal}.npz")
        row = f[(f.goal == goal) & (f.beat == "full") & (f.case == "solo")].iloc[0]
        J = (
            z["force_world"][:, 0].astype(float).sum(0) / 480
            + np.array(REF["gravity"]) * sum(REF["mass"]) * 10
        )
        np.testing.assert_allclose(
            J, row[["impulse_Px", "impulse_Py", "impulse_Pz"]].to_numpy(float), atol=3e-6
        )
        g = b[b.goal == goal].groupby("beat").sum(numeric_only=True)
        for axis in "xyz":
            d = np.diff(g["spin" + axis] + g["orbital" + axis])
            np.testing.assert_allclose(
                d, f[(f.goal == goal) & (f.case == "solo") & (f.beat != "full")]["change_H" + axis], atol=1e-8
            )
        saved = json.loads((root / "tables" / f"{goal}.json").read_text())
        np.testing.assert_array_equal(saved["measured_start"]["joint"], z["joint"][0, 0])
