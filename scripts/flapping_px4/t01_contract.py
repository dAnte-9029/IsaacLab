"""Offline contracts. No sample reader or simulation imports."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

MANIFEST = "8afb8623bf7174e4da5b2044f644331b8b251433fed3576f6dcdab470935bcb5"
D = np.diag([1, -1, -1])
DAYS = {"2026-09-" + r["day"]: r["partition"]
        for r in csv.DictReader(Path(__file__).with_name("t01_days.csv").read_text().splitlines())}
LARGE = np.array([.05, .10, .10, .05])
SMALL = np.array([.02, .04, .04, .02])


def partition(rows):
    """Group by full log digest before flight ID. Reject any shared outside assignment."""
    train = [r for r in rows if r["split"] == "train" and r["flight_date"].startswith("2026-09-")]
    dates = {}
    keys = set()
    short = set()
    for r in train:
        h, date = r["sha256"], r["flight_date"]
        fid = r["flight_id"]
        prefix, segment = fid.split(":")
        if len(h) != 64 or prefix != h or not segment.isdecimal() or date not in DAYS:
            raise ValueError("unverified key/date")
        bytes.fromhex(h)
        if dates.setdefault(h, date) != date or fid in keys or (h[:10], segment) in short:
            raise ValueError("ambiguous identity")
        keys.add(fid)
        short.add((h[:10], segment))
    for r in rows:
        if r["sha256"] in dates and (r["split"] != "train" or r["flight_date"] != dates[r["sha256"]]):
            raise ValueError("cross-split log")
    return {r["flight_id"]: DAYS[r["flight_date"]] for r in train}


def registered_train(root):
    """Optional C0 metadata entry. Never called by the summary rebuild."""
    reg = root / ".worktrees/periodic-architecture-v22"
    registry = yaml.safe_load((reg / "configs/data/velocity_rate_dataset_registry.yaml").read_text())
    key = "velocity_rate_multistep_v1"
    spec = registry["datasets"][key]
    if registry["default_dataset_id"] != key or spec["manifest_sha256"] != MANIFEST:
        raise ValueError("wrong registration")
    cfg = yaml.safe_load((reg / spec["config_path"]).read_text())
    split = root / spec["repository_relative_root"] / "split_manifest.json"
    return verify(root / spec["manifest_path"], split, cfg["source_root"], cfg["split_dates"]["train"])


def verify(manifest, split, source, dates):
    """Never infer a full identity from a public prefix."""
    if hashlib.sha256(Path(manifest).read_bytes()).hexdigest() != MANIFEST:
        raise ValueError("manifest mismatch")
    meta = json.loads(Path(split).read_text())
    allowed = partition(meta["assignments"])
    if (meta["dataset_id"] != "velocity_rate_multistep_v1" or len(allowed) != 94
            or list(map(str, dates)) != meta["dates"]["train"]
            or set(DAYS) != {d for d in meta["dates"]["train"] if d.startswith("2026-09-")}):
        raise ValueError("registration mismatch")
    checked = set()
    for row in meta["assignments"]:
        if row["split"] != "train" or row["flight_id"] not in allowed:
            continue
        path = (Path(source) / row["log_path"]).resolve()
        if not path.is_relative_to(Path(source).resolve()):
            raise ValueError("invalid path")
        key = path, row["sha256"]
        if key not in checked:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != key[1]:
                    raise ValueError("log mismatch")
            checked.add(key)
    return allowed


def frd(rotation):
    return D @ rotation @ D


def at_point(v, a, omega, alpha, arm):
    tangential = np.cross(omega, arm)
    return v + tangential, a + np.cross(alpha, arm) + np.cross(omega, tangential)


def mix(left, right, physical=False):
    return (left + right) / 2, (left - right) / 2 if physical else (right - left) / 2


def decode(f, s, d, rud):
    return f, rud, s + d, s - d


def tick_us(t, epoch):
    """Index of first 60 Hz tick at or after t, both arguments integer us."""
    return -((epoch - t) * 60 // 1_000_000)


def history(available, values, t):
    times = np.asarray(available)
    if np.any(np.diff(times) < 0):
        raise ValueError("availability out of order")
    j = times.searchsorted(t, side="right")
    if not j:
        raise ValueError("no causal history")
    return values[j - 1], t - times[j - 1]


def disjoint(candidates):
    """One raw log, one horizon family, sorted by decision time. Half-open support."""
    end = None
    for t, stop in sorted(candidates):
        if stop <= t:
            raise ValueError("invalid support")
        if end is None or t - 500_000 >= end:
            yield t, stop
            end = stop


def longest(delta, dt, limit):
    sign, duration, peak = 0, 0, 0
    for v, step in zip(delta, dt):
        new = int(np.sign(v)) if abs(v) >= limit else 0
        duration = (duration if sign == new else 0) + step if new else 0
        peak = max(peak, duration)
        sign = new
    return peak


def classify(times, raw, t, stop):
    """Merged native publication times with held [motor,L,R,rudder]. Quality checked upstream."""
    times, raw = np.asarray(times, dtype=np.int64), np.asarray(raw, dtype=float)
    if np.any(np.diff(times) <= 0) or stop <= t or raw.shape != (len(times), 4):
        raise ValueError("invalid command stream")
    i, j = times.searchsorted(t, side="right") - 1, times.searchsorted(stop)
    if i < 0 or not np.isfinite(raw[i:j]).all():
        raise ValueError("missing input")
    dt = np.diff(np.r_[t, times[i + 1:j], stop])
    m, l, r, rud = (raw[i:j] - raw[i]).T
    du = np.column_stack((m, *mix(l, r), rud))
    mean = np.average(du, axis=0, weights=dt)
    rms = np.sqrt(np.average(du**2, axis=0, weights=dt))
    power = (rms / LARGE)**2
    share = power / power.sum() if power.sum() else power
    span = np.array([longest(x, dt, k) for x, k in zip(du.T, LARGE)])
    sustained = (rms >= LARGE) & (abs(mean) >= .6 * rms) & (span >= 100_000)
    labels = []
    for n, name in enumerate(("motor", "common", "diff", "rudder")):
        if sustained[n] and share[n] >= .65:
            labels.append(name + ("+" if mean[n] > 0 else "-"))
        if du[:, n].max() >= LARGE[n] and du[:, n].min() <= -LARGE[n]:
            labels.append(name + "_reverse")
    for a, b, name in ((0, 1, "mc"), (2, 3, "dr")):
        if sustained[a] and sustained[b]:
            labels.append(name + "".join("+" if mean[k] > 0 else "-" for k in (a, b)))
    if (rms <= SMALL).all():
        labels.append("small")
    side = np.sqrt(np.average(np.column_stack((l, r))**2, weights=dt, axis=0))
    if side[0] >= .1 and side[1] <= .04:
        labels.append("left_only")
    if side[1] >= .1 and side[0] <= .04:
        labels.append("right_only")
    return dict(labels=labels or ["mixed"], mean=mean, rms=rms, share=share,
                sustained_us=span, side_rms=side, variation=abs(np.diff(du, axis=0)).sum(axis=0))


def index(starts, times, raw, available, state, quality, horizon_us):
    """Starts already eligible from history. Quality is a frozen support mask, never a response."""
    for t, stop in disjoint((t, t + horizon_us) for t in starts):
        initial, age = history(available, state, t)
        yield t, stop, initial, age, classify(times, raw, t, stop), quality[t]
