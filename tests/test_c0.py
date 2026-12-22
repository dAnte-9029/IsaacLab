"""Pure codec tests and independent replay checks on the recorded native plant."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/flapping_px4"))
from c0_native import codec, mix
from c0_analysis import end, at


def test_actions():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ac",
        Path(__file__).resolve().parents[1]
        / "source/flapping_bot/flapping_bot/direct/flapping_bot/action_contract.py",
    )
    ac = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ac)
    center = torch.tensor([3.743225, -0.0624, -0.03485, 0.004295])
    pulse = torch.diag(torch.tensor([0.2, 0.035, 0.035, 0.035]))
    bounds = torch.tensor(
        [
            [0.0, 0.7105, 0.0, -0.7105],
            [5.0, -0.7105, 0.0, 0.7105],
            [-1.0, 0.0, 1.0, 1.0],
            [6.0, 0.0, -1.0, -1.0],
        ]
    )
    u = torch.vstack((center, center + pulse, center - pulse, bounds))
    a, y = codec(
        u,
        dict(minimum_frequency_hz=0.0, maximum_frequency_hz=5.0),
        dict(lower_limit_rad=-0.7105, upper_limit_rad=0.7105),
        ac,
    )
    assert a.abs().max() == 1
    torch.testing.assert_close(y[:, 0], u[:, 0].clamp(0, 5))
    torch.testing.assert_close(y[:, 1:], mix(u)[:, 1:].clamp(-0.7105, 0.7105))
    torch.testing.assert_close(y[1:5] + y[5:9], 2 * y[:1].expand(4, 4))
    torch.testing.assert_close(y[3, 2] - y[0, 2], y[0, 3] - y[3, 3])


def test_truncation():
    f = np.zeros((10, 7), bool)
    assert end(f) == 11
    f[4, 1] = True
    assert end(f) == 5
    with pytest.raises(ValueError):
        at(pd.DataFrame({"x": range(5)}), 4.001)


@pytest.fixture(scope="module")
def run():
    if not os.getenv("C0_OUT"):
        pytest.skip("set C0_OUT to a completed native run")
    return Path(os.environ["C0_OUT"])


def test_reset_and_long(run):
    errors = json.loads((run / "fixed/reset.json").read_text())
    assert max(max(v.values()) for v in errors.values()) == 0
    x = np.load(run / "fixed/eight.npz")
    for name in ["fixed/repeat", "fixed/long", "before/eight"]:
        y = np.load(run / (name + ".npz"))
        for k in [
            "phase",
            "frequency",
            "joint",
            "joint_velocity",
            "history",
            "position",
            "velocity",
            "omega",
            "total",
        ]:
            np.testing.assert_array_equal(x[k][:, 0], y[k][: len(x[k]), 0])
    assert not x["flags"].any()
    z = np.load(run / "fixed/long.npz")
    n = end(z["flags"][:, 0])
    assert n % 8 == 0 and z["flags"][n - 1, 0, 2]
    assert not z["flags"][:, :, 5:].any()


def test_phase_acceleration(run):
    z = np.load(run / "fixed/pulse.npz")
    old = np.load(run / "before/pulse.npz")
    np.testing.assert_array_equal(old["twist"][1:], old["analytic"][:-1])
    for i in [2, 3]:
        for k in (392, 424, 632, 664):
            assert abs(old["analytic"][k, i] - old["twist"][k, i]) > 0.1
        assert abs(old["am_current"][:, i] - old["am"][:, i]).max() > 1e-4
    alpha = (z["governor"] - z["frequency"][:-1]) * (2 * np.pi / 0.0375)
    for k in ["flap", "twist", "analytic"]:
        np.testing.assert_allclose(z[k], alpha, atol=6e-5)
    np.testing.assert_array_equal(z["qdd"], z["qdd_expected"])
    np.testing.assert_allclose(
        z["frequency"][1:],
        z["governor"] + (z["frequency"][:-1] - z["governor"]) * np.exp(-1 / 480 / 0.0375),
        atol=4e-7,
    )


def test_wrench_alignment(run):
    z = np.load(run / "fixed/pulse.npz")
    f = z["link"][..., :3]
    m = z["link"][..., 3:]
    n = f.shape
    R = Rotation.from_quat(z["link_quat"][..., [1, 2, 3, 0]].reshape(-1, 4))
    Q = Rotation.from_quat(np.repeat(z["quat"][:-1, ..., [1, 2, 3, 0]], 3, axis=1).reshape(-1, 4))
    world = R.apply(f.reshape(-1, 3)).reshape(n)
    arm = z["link_com"] - z["link_com"][:, :, :1]
    moment = R.apply(m.reshape(-1, 3)).reshape(n) + np.cross(arm, world)
    total = np.concatenate([Q.inv().apply(v.reshape(-1, 3)).reshape(n) for v in (world, moment)], -1)
    np.testing.assert_allclose(total.sum(2), z["total"], atol=6e-6)
    np.testing.assert_allclose(total[:, :, 1:], z["section_sum"], atol=4e-6)
    np.testing.assert_allclose(world.sum(2), z["force_world"], atol=7e-6)
    assert len(f) == len(z["t"]) - 1


def test_independent_sections_and_pairs(run):
    z = np.load(run / "fixed/long.npz")
    t = z["t"][:, 0]
    t8 = np.interp(16 * np.pi, z["phase"][:, 0], t)
    t7 = np.interp(14 * np.pi, z["phase"][:, 0], t)
    ts = np.r_[t7, t[(t > t7) & (t < t8)], t8]
    vz = np.interp(ts, t, z["velocity"][:, 0, 2])
    row = pd.read_csv(run / "review/beats.csv").iloc[7]
    assert abs(row.avg_vz - np.average((vz[1:] + vz[:-1]) / 2, weights=np.diff(ts))) < 1e-8
    assert abs(np.interp(t8, t, z["position"][:, 0, 2]) - row.end_z) < 1e-8
    p = np.load(run / "fixed/pulse.npz")
    k = np.flatnonzero(p["phase"][::8, 0] >= 6 * np.pi)[0] * 8
    assert k == 392 and len(p["request"]) == k + 90 * 8
    assert not p["flags"].any() and not p["clipped"].any()
    np.testing.assert_allclose(p["target"], p["decoded"], atol=5e-7)
    response = pd.read_csv(run / "review/response.csv")
    for j, label in enumerate("fsdr"):
        for i, sign in [(2 + 2 * j, "plus"), (3 + 2 * j, "minus")]:
            changed = np.where(p["request"][:, i] != p["request"][:, 0])
            np.testing.assert_array_equal(changed[0], np.arange(k, k + 240))
            assert (changed[1] == j).all()
            off = k + 240
            s = response.query("basis=='time' and when=='off' and kind==@sign and channel==@label").iloc[0]
            for key, cols in [
                ("omega", ["p", "q", "r"]),
                ("velocity", ["vx", "vy", "vz"]),
                ("position", ["x", "y", "z"]),
            ]:
                np.testing.assert_array_equal(p[key][: k + 1, i], z[key][: k + 1, i])
                np.testing.assert_allclose(
                    s[cols].to_numpy(float), p[key][off, i].astype(float) - z[key][off, i], atol=1e-8
                )
