"""Offline C1C summaries only. Angles in degrees, time in seconds."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HZ = 480
B = np.array([[1., 1.], [1., -1.]])
G_FRD = np.diag([-1., 1., -1.])
FRD_FLU = np.diag([1., -1., -1.])


def pwm(u, inverse=False):
    offset = np.array([1600., 1600., 1100., 1300.])
    scale = np.array([-600., 600., 800., -500.])
    return (u-offset)/scale if inverse else offset+scale*u


def about(moment, force, old_minus_new):
    return moment + np.cross(old_minus_new, force)


def mixed(j):
    return B @ j @ B / 2


def skew(rate, seconds):
    return (np.asarray(rate)*seconds) @ B / 2


def integral(q, cmd, x):
    """Integral of measured minus ZOH command up to fractional step indices."""
    area = ((q[1:]+q[:-1])/2-cmd)/HZ
    sums = np.vstack([np.zeros(2), area.cumsum(axis=0)])
    i = np.minimum(np.floor(x).astype(int), len(cmd)-1)
    f = (x-i)[:, None]
    return sums[i]+f*(q[i]-cmd[i]+f*(q[i+1]-q[i])/2)/HZ


def peak(x):
    return np.max(np.abs(x), axis=0)


def case(z, i, speed, name):
    # C1C physical step starts. Include endpoint only for integration and rates.
    n = 20*HZ
    def read(key, length=n+1):
        x = z[key][:length, i].astype(float)
        assert len(x) == length and np.isfinite(x).all()
        return x
    np.testing.assert_allclose(read("t"), np.arange(n+1)/HZ, atol=2e-6)
    phase = read("phase")
    assert np.all(np.diff(phase) > 0)
    cmd = np.degrees(read("target", n)[:, 2:])
    q = np.degrees(read("joint")[:, 3:])
    v = np.degrees(read("joint_velocity")[:, 3:])
    raw = read("raw", n//8).repeat(8, axis=0)
    sd = cmd @ B/2
    np.testing.assert_allclose(sd, np.degrees(read("request", n)[:, 1:3]), atol=2e-6)
    change = sd-sd[0]
    np.testing.assert_allclose(change, raw[:, 1:3], atol=4e-6)
    err = (q[:-1]-cmd) @ B/2
    start = 5*HZ
    j = start+np.argmax(abs(err[start:, 0]))
    end = np.arange(start+96, n+1)
    impulse = (integral(q, cmd, end)-integral(q, cmd, end-96)) @ B/2
    k = np.where(phase >= phase[start]+2*np.pi)[0]
    left = np.interp(phase[k]-2*np.pi, phase, np.arange(n+1))
    mean = (integral(q, cmd, k)-integral(q, cmd, left)) @ B/2*HZ/(k-left)[:, None]
    row = dict(V=speed, case=name, time=j/HZ)
    def pair(label, vals, axes="LR"):
        row.update({label+a: val for a, val in zip(axes, vals)})
    for key, x in zip(("cmd", "actual", "rate"), (cmd, q, v)):
        pair(key, x[j])
    for key, x in zip(("req", "delta", "err", "maxDelta", "maxErr", "maxInt02", "maxBeat"),
                      (sd[j], change[j], err[j], peak(change[start:]), peak(err[start:]),
                       peak(impulse), peak(mean))):
        pair(key, x, "SD")
    row["clipSteps"] = int(read("clipped", n).any(1).sum())
    row["bankCapAtPeak"] = int(abs(raw[j, 3]-raw[j, 4]) > 1e-8)
    row["slewAtPeak"] = int(read("limited", n)[j])
    row["jointSteps"] = int(((abs(change[:, 1]) >= 10) & (abs(change[:, 0]) >= .025)).sum())
    row["maxS_at10"] = (peak(change[abs(change[:, 1]) >= 10, 0])
                        if peak(change[:, 1]) >= 10 else "NA")
    fine = abs(change[:, 0]) >= .025
    row["maxD_at025"] = peak(change[fine, 1]) if fine.any() else "NA"
    actual_change = q[:-1] @ B/2 - sd[0]
    row["maxActualD"] = peak(actual_change[:, 1])
    row["actualJointSteps"] = int(((abs(actual_change[:, 1]) >= 10) &
                                   (abs(actual_change[:, 0]) >= .025)).sum())
    row["D_atPeakS"] = change[np.argmax(abs(change[:, 0])), 1]
    fastest = int(np.argmax(abs(v[:-1]).max(axis=1)))
    row["maxRateTime"] = fastest/HZ
    pair("fastRate", v[fastest])
    pair("fastErr", err[fastest], "SD")
    pair("fastDelta", change[fastest], "SD")
    row["maxActualD_atFineReq"] = peak(actual_change[fine, 1]) if fine.any() else "NA"
    row["minBeatSec"] = ((k-left)/HZ).min()
    row["maxBeatSec"] = ((k-left)/HZ).max()
    for key, x in (("cmdMin", cmd.min(0)), ("cmdMax", cmd.max(0)),
                   ("qMin", q.min(0)), ("qMax", q.max(0)), ("maxRate", peak(v))):
        pair(key, x)
    return row


def main():
    writer = None
    for speed in (8.7, 9.25):
        for mode, names in [("base", ["base"]), ("ramp", ["ramp"]), ("final", ["left", "right"])]:
            with np.load(HERE.parents[2]/"logs"/"c1c_1224"/f"{speed}-{mode}"/"run.npz") as z:
                for i, name in enumerate(names):
                    row = case(z, i, speed, name)
                    if writer is None:
                        writer = csv.DictWriter(sys.stdout, row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow({k: f"{v:.7g}" if isinstance(v, float) else v for k,v in row.items()})


if __name__ == "__main__":
    main()
