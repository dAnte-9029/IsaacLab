"""C0 strict kernel on single-flight projections, without importing the mixed C0 runner."""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
import t02_level
from unittest.mock import patch

controls = ["control_" + x + "_normalized" for x in ("flap_motor", "left_elevon", "right_elevon", "rudder")]
cols = (
    "sampling_group timestamp_us segment_id valid_encoder valid_frequency valid_history_state valid_control valid_status failsafe excluded review gap_boundary reset_boundary control_gap relative_flap_phase_unwrapped_rad flap_frequency_hz position_ned_m_z".split()
    + controls
)
cols += [
    p + c
    for p, axes in [
        ("velocity_ned_m_s_", "xyz"),
        ("angular_velocity_body_rad_s_", "xyz"),
        ("attitude_q_", "xyzw"),
    ]
    for c in axes
]


def strict(g, hall, air):
    a = dict(timestamp=air.timestamp_us.values, airspeed_source=air.airspeed_source.values,
             true_airspeed_m_s=air.true_airspeed_m_s.values)
    events = hall[hall.in_reviewed_flight]
    t = g.timestamp_us.to_numpy(dtype=np.int64)
    assert (np.diff(t) > 0).all()
    j = np.searchsorted(a["timestamp"], t, "right") - 1
    tas = a["true_airspeed_m_s"][j].astype(float)
    good = (
        (j >= 0) & (t - a["timestamp"][j] <= 200000) & np.isin(a["airspeed_source"][j], [1, 2, 3]) & (tas > 0)
    )
    for c in "valid_encoder valid_frequency valid_history_state valid_control valid_status".split():
        good &= g[c].to_numpy(bool)
    for c in "failsafe excluded review gap_boundary reset_boundary control_gap".split():
        good &= ~g[c].to_numpy(bool)
    q = g[cols[-4:]].to_numpy(float)
    bad = ~np.isfinite(q).all(1) | (np.linalg.norm(q, axis=1) < 0.9)
    q[bad] = [0, 0, 0, 1]
    angles = np.rad2deg(np.unwrap(Rotation.from_quat(q).as_euler("xyz"), axis=0))
    vel = g[cols[-10:-7]].to_numpy()
    rates = g[cols[-7:-4]].to_numpy()
    freq = g.flap_frequency_hz.to_numpy()
    phase = g.relative_flap_phase_unwrapped_rad.to_numpy()
    values = np.column_stack(
        [
            tas,
            freq,
            rates,
            angles,
            -vel[:, 2],
            np.linalg.norm(vel[:, :2], axis=1),
            -g.position_ned_m_z,
            g[controls],
            phase,
        ]
    )
    good &= ~bad & np.isfinite(values).all(1)
    names = (
        "tas frequency p q r roll pitch yaw climb groundspeed height motor left right rudder phase".split()
    )
    times = events.timestamp_us.to_numpy(np.int64)
    count = events.pulse_count.to_numpy(int)
    seg = g.segment_id.to_numpy()
    raw = (
        (tas >= 8)
        & (tas < 10)
        & (freq >= 3)
        & (freq < 4)
        & (abs(rates[:, 0]) < 0.5)
        & (abs(rates[:, 2]) < 0.25)
    )
    rows = []
    for k, (l, r) in enumerate(zip(times, times[1:])):
        duration = (r - l) * 1e-6
        if count[k + 1] - count[k] != 1 or not 0.18 <= duration <= 0.45:
            continue
        i = np.searchsorted(t, l, "right") - 1
        end = np.searchsorted(t, r)
        if i < 0 or end >= len(t):
            continue
        z = slice(i, end + 1)
        if not good[z].all() or np.any(np.diff(t[z]) > 40000) or np.any(seg[z] != seg[i]):
            continue
        if np.any(np.diff(phase[z]) < -0.01) or np.any(np.diff(phase[z]) > 1.2):
            continue
        ts = np.r_[l, t[i + 1 : end], r]
        v = values[z].copy()
        for pos, ix, at in [(0, 0, l), (-1, -2, r)]:
            frac = (at - t[i if ix == 0 else end - 1]) / (t[i + 1] - t[i] if ix == 0 else t[end] - t[end - 1])
            v[pos] = v[ix] + frac * (v[ix + 1] - v[ix])
        avg = np.average((v[1:] + v[:-1]) / 2, axis=0, weights=np.diff(ts))
        if abs((v[-1, -1] - v[0, -1]) / (2 * np.pi) - 1) > 0.12 or abs(avg[1] * duration - 1) > 0.12:
            continue
        d = dict(zip(names, avg))
        stable = (
            abs(d["p"]) < 0.5
            and abs(d["r"]) < 0.25
            and abs(d["q"]) < 0.35
            and abs(d["roll"]) < 12
            and abs(v[-1, 7] - v[0, 7]) < 5
            and abs(d["climb"]) < 0.7
            and abs(v[-1, 10] - v[0, 10]) < 0.25
            and np.ptp(v[:, 12:15], axis=0).max() < 0.25
            and abs(v[:, 12:15]).max() < 0.9
        )
        strict = 8 <= avg[0] < 10 and 3 <= avg[1] < 4
        near = 7 <= avg[0] < 11 and 3 <= avg[1] < 4.5
        rows.append(
            dict(
                d,
                k=k,
                start=l,
                stop=r,
                seconds=duration,
                strict=stable and strict,
                near=stable and near,
                raw_s=np.diff(ts) @ raw[i:end].astype(float) * 1e-6,
                segment=seg[i],
                dyaw=v[-1, 7] - v[0, 7],
                dh=v[-1, 10] - v[0, 10],
                dg=v[-1, 9] - v[0, 9],
                dtas=v[-1, 0] - v[0, 0],
            )
        )
    runs = []
    for row in rows:
        if not row['strict']:
            continue
        if not runs or not contiguous(runs[-1][-1], row):
            runs.append([])
        runs[-1].append(row)
    for run in runs:
        df = pd.DataFrame(run)
        if df.seconds.sum() >= 2:
            yield df


def contiguous(left, right):
    return (left['stop'] == right['start'] and left['segment'] == right['segment']
            and all(abs(left[k]-right[k]) <= .45 for k in ['tas','groundspeed']))


def describe(k,d):
    rows = []
    for j,r in enumerate(strict(d['state'], d['h'], d['tas'])):
        tas,f = np.average(r[['tas','frequency']],axis=0,weights=r.seconds)
        lo,hi = r.start.iloc[0],r.stop.iloc[-1]
        base = dict(segment=j+1,beats=len(r),tas=tas,f=f,seconds=r.seconds.sum(),
                    near87=abs(tas-8.70)<=.25 and abs(f-3.602483823)<=.10,
                    near925=abs(tas-9.25)<=.25 and abs(f-3.762430071)<=.10)
        try:
            with patch.object(t02_level,"read",return_value=d):
                g = pd.DataFrame(t02_level.segment(k,lo,hi,"strict"))
            assert len(g)==len(r)
        except (AssertionError,ValueError,IndexError):
            rows.append(dict(**base,complete=False,quiet=False))
            continue
        turn,dp,dv,dh,vz = g[['dCourse','dPitch','dGround','dh','vzInt']].sum()
        da = g.grid.iloc[-1]-g.grid.iloc[0]
        quiet = (abs(turn)<=5 and abs(dp)<=1 and abs(dv)<=.35 and abs(da)<=.5 and
                 max(abs(dh),abs(vz))<=.2*g.dt.sum() and abs(g.q.mean())<=.03)
        rows.append(dict(**base,complete=True,quiet=quiet,pitch=g.pitch.mean(),grid=g.grid.mean(),
                         d87=g.pitch.mean()-7.6336,d925=g.pitch.mean()-6.7498,
                         turn=turn,dPitch=dp,dGround=dv,dTas=da,dh=dh,vz=vz,deriv=g.deriv.sum(),
                         q=g.q.mean(),hz=g.hz.mean(),df=g.hz.iloc[-1]-g.hz.iloc[0],
                         minHz=g.hz.min(),maxHz=g.hz.max(),minPitch=g.pitch.min(),maxPitch=g.pitch.max(),
                         samples=g.samples.sum(),switches=g.switches.sum(),linear=g.linear.mean()))
    return rows
