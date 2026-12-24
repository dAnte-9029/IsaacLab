"""Phase sections. Solver x uses m/s, FLU degrees, body rad/s, Hz, s/d/r degrees."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from scipy.integrate import trapezoid

ROOT = Path(__file__).resolve().parents[2]
C0 = ROOT / "docs/audits/2026-12-22-c0"
REF = json.loads((C0 / "plant.json").read_text())
V, P, F, S, R, D = REF["best"]
X0 = np.array([V, 0, 0, 0, -P, 0, 0, 0, 0, F, S, D, R])
KEYS = "vx vy vz roll pitch yaw p q r f s d rud".split()
RES = "vx vy vz roll pitch yaw p q r y z TAS".split()
LIMIT = np.array([0.01] * 3 + [0.03] * 3 + [0.005] * 3 + [0.003, 0.003, 0.05])
SCALE = np.array([0.3, 0.3, 0.3, 2, 2, 2, 0.1, 0.1, 0.1, 0.2, 1, 1, 1])
FD = np.array([0.01] * 3 + [0.08] * 3 + [0.005] * 3 + [0.008, 0.04, 0.08, 0.08])
LO = np.array([6, -1.5, -2, -8, -22, -10, -1, -2, -1, 2.4, -18, -12, -12])
HI = np.array([12, 1.5, 2, 8, 0, 10, 1, 2, 1, 4.95, 14, 12, 12])
PROTOCOL = dict(
    order=KEYS,
    residual=RES,
    tolerance=LIMIT.tolist(),
    scale=SCALE.tolist(),
    difference=FD.tolist(),
    low=LO.tolist(),
    high=HI.tolist(),
    mechanism=REF["old"]["tolerances"],
    screen="all first three, no startup removal",
    resolution="same-slot replay, duplicate slots, linear minus cubic. Report, never relax limits. Dynamic odd response must exceed 3x slot/repeat noise.",
    score="10s no event, |y|peak<=1, |final dz|<=1, TAS relative RMS<=.10, equal cycle roll and yaw RMS<=5 deg wrt zero, last 5 yaw rate<=.3 deg/s and climb<=.10 m/s absolute; roll peak<=35 deg and per servo within .5deg of limit <=5%",
    budget="at most 12 local Jacobians per target, 3-beat screen. interpolate intermediate only if needed",
)


def command(x):
    return np.concatenate((x[..., 9:10], np.radians(x[..., 10:13])), axis=-1)


def xyz(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def continuous(q):
    q = q.copy()
    q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(-1) < 0, -1, 1), axis=0)[..., None]
    return q


def angles(q):
    return np.degrees(np.unwrap(xyz(continuous(q)).as_euler("xyz"), axis=0))


def sections(ph):
    ph = np.unwrap(ph.astype(float))
    assert np.all(np.diff(ph) > 0)
    return np.interp(
        2 * np.pi * np.arange(int((ph[-1] - ph[0]) / (2 * np.pi)) + 1), ph - ph[0], np.arange(len(ph))
    )


def point(v, t):
    j = min(int(t), len(v) - 2)
    return v[j] + (v[j + 1] - v[j]) * (t - j)


def average(v, a, b):
    j = np.arange(int(a) + 1, int(np.ceil(b)))
    return trapezoid(np.vstack((point(v, a), v[j], point(v, b))), np.r_[a, j, b], axis=0) / (b - a)


def values(z, i):
    v = z["velocity"][:, i].astype(float)
    return np.column_stack(
        (v, angles(z["quat"][:, i]), z["omega"][:, i], z["position"][:, i, 1:], np.linalg.norm(v, axis=1))
    )


def residuals(z, i, target, count, cubic=False):
    v = values(z, i)
    s = sections(z["phase"][:, i])[: count + 1]
    assert len(s) == count + 1
    if cubic:
        sp = CubicSpline(np.arange(len(v)), v)
        ends = sp(s)
        means = [sp.integrate(a, b)[-1] / (b - a) for a, b in zip(s, s[1:])]
    else:
        ends = np.array([point(v, t) for t in s])
        means = [average(v[:, -1:], a, b)[0] for a, b in zip(s, s[1:])]
    return np.column_stack((np.diff(ends[:, :11], axis=0), np.array(means) - target))


def perturb(x, roll=0.0, side=0.0):
    y = x.copy()
    y[3] += roll
    y[:3] += Rotation.from_euler("xyz", x[3:6], degrees=True).apply([0, side, 0])
    return y


def first(flags):
    j = np.flatnonzero(flags.any(axis=1))
    return int(j[0] + 1) if len(j) else None
