"""E5 train only. Use flap-train-gpu Python. No target or mixed sample tables."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from pyulog import ULog
from scipy.spatial.transform import Rotation
from concurrent.futures import ThreadPoolExecutor

root = Path("/home/zn/flap-system-identification")
reg = root / ".worktrees/periodic-architecture-v22"
key = "velocity_rate_multistep_v1"
registry = yaml.safe_load((reg / "configs/data/velocity_rate_dataset_registry.yaml").read_text())
assert registry["default_dataset_id"] == key
spec = registry["datasets"][key]
cfg = yaml.safe_load((reg / spec["config_path"]).read_text())
assert hashlib.sha256((root / spec["manifest_path"]).read_bytes()).hexdigest() == spec["manifest_sha256"]
D = root / spec["repository_relative_root"]
s = json.loads((D / "split_manifest.json").read_text())
dates = [str(x) for x in cfg["split_dates"]["train"]]
assert s["dataset_id"] == key and dates == s["dates"]["train"]
allowed = {
    x["flight_id"]: x
    for x in s["assignments"]
    if x["split"] == "train" and x["flight_date"] in dates and x["flight_date"].startswith("2026-09")
}
assert not any(
    x["split"] != "train" and x["sha256"] in {v["sha256"] for v in allowed.values()} for x in s["assignments"]
)


def read(name, cols, ids):
    assert set(ids) <= allowed.keys()
    return pd.read_parquet(
        D / (name + "_train.parquet"), columns=["flight_id"] + cols, filters=[("flight_id", "in", list(ids))]
    )


h = read("native_hall_event", ["timestamp_us", "pulse_count", "in_reviewed_flight"], allowed)
h = h[h.in_reviewed_flight]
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
data = read("samples", cols, h.flight_id.unique())
data = data[data.sampling_group == "main_50hz"]
out = Path(sys.argv[1])
out.mkdir(exist_ok=False, parents=True)


def flight(item):
    fid, g = item
    entry = allowed[fid]
    path = Path(cfg["source_root"]) / entry["log_path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    a = (
        ULog(str(path), message_name_filter_list=["airspeed_validated"])
        .get_dataset("airspeed_validated")
        .data
    )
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
    events = h[h.flight_id == fid]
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
    return fid, rows


summary = []
segments = []
support = []
with ThreadPoolExecutor(4) as pool:
    for fid, rows in pool.map(flight, data.groupby("flight_id")):
        ref = dict(date=allowed[fid]["flight_date"], flight=fid[:10] + "-" + fid.split(":")[1])
        for mode in ["strict", "near"]:
            runs = []
            for row in rows:
                if not row[mode]:
                    continue
                if (
                    not runs
                    or runs[-1][-1]["stop"] != row["start"]
                    or runs[-1][-1]["segment"] != row["segment"]
                    or abs(runs[-1][-1]["tas"] - row["tas"]) > 0.45
                    or abs(runs[-1][-1]["groundspeed"] - row["groundspeed"]) > 0.45
                ):
                    runs.append([])
                runs[-1].append(row)
            lengths = []
            for run in runs:
                df = pd.DataFrame(run)
                dt = df.seconds.sum()
                lengths.append(dt)
                if mode == "strict" and dt >= 2:
                    support.append(
                        df[
                            [
                                "start",
                                "stop",
                                "tas",
                                "frequency",
                                "p",
                                "q",
                                "r",
                                "roll",
                                "pitch",
                                "climb",
                                "groundspeed",
                                "motor",
                                "left",
                                "right",
                                "rudder",
                                "dh",
                                "dg",
                                "dyaw",
                            ]
                        ].assign(flight=ref["flight"], run_start=run[0]["start"])
                    )
                keys = "tas frequency p q r roll pitch climb groundspeed motor left right rudder".split()
                segments.append(
                    dict(
                        ref,
                        mode=mode,
                        start_us=run[0]["start"],
                        end_us=run[-1]["stop"],
                        beats=len(run),
                        seconds=dt,
                        endpoint_yaw_deg=df.dyaw.sum(),
                        endpoint_dh_m=df.dh.sum(),
                        endpoint_dV_mps=df.dg.sum(),
                        endpoint_dTAS_mps=df.dtas.sum(),
                        yaw_change=df.yaw.iloc[-1] - df.yaw.iloc[0],
                        dh=df.height.iloc[-1] - df.height.iloc[0],
                        dV=df.groundspeed.iloc[-1] - df.groundspeed.iloc[0],
                        **dict(zip(keys, np.average(df[keys], axis=0, weights=df.seconds)))
                    )
                )
            summary.append(
                dict(
                    ref,
                    mode=mode,
                    reliable_s=sum(x["seconds"] for x in rows),
                    raw_grid_s=sum(x["raw_s"] for x in rows),
                    runs=len(runs),
                    seconds=sum(lengths),
                    longest=max(lengths, default=0),
                    median=np.median(lengths) if lengths else 0,
                    continuous_2s=sum(x for x in lengths if x >= 2),
                )
            )
if support:
    pd.concat(support).to_csv(out / "train_beats.csv", index=False)
pd.DataFrame(summary).to_csv(out / "flights.csv", index=False)
df = pd.DataFrame(segments).sort_values("seconds", ascending=False)
df[df.seconds >= 1].to_csv(out / "segments.csv", index=False)
for mode, g in df.groupby("mode"):
    print(mode, len(g), g.seconds.sum(), g.flight.nunique(), g.date.nunique())
    for threshold in (2, 5):
        x = g[g.seconds >= threshold]
        print(threshold, len(x), x.seconds.sum(), x.flight.nunique(), x.date.nunique())
    print(g.head(3).to_string(index=False))
