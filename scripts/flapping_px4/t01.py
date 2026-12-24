"""Rebuild T01 from published C0/C1A summaries and static geometry only."""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from t01_contract import DAYS, decode, mix

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "docs/audits"
C0 = AUDIT / "2026-12-22-c0"
C1 = AUDIT / "2026-12-22-c1a"
A = np.array([[0, .3], [.525769, .272445], [.707129, .183544], [.750, 0]])
KEY = ["date", "flight", "start_us", "end_us"]


def write(frame, path):
    frame.to_csv(path, index=False, float_format="%.9g", na_rep="NA")


def motion(phi, a=False):
    s, c = np.sin(phi), np.cos(phi)
    if not a:
        return .5128340125083923 * np.array([s, c, -s])
    k = .5775
    b = 1 + (k*s)**2
    return np.array([np.arctan(k*s), k*c/b, -k*s/b - 2*k**3*s*c**2/b**2])


def moments(edges, left, right):
    # Two-point Gauss is exact through cubic r^2 c for each linear piece.
    weights = np.diff(edges) / 2
    x = np.array([-1, 1])[:, None] / np.sqrt(3)
    r = edges[:-1] + (1 + x)*weights
    c = left + (1 + x)*(right - left)/2
    return np.array([(weights*c).sum(), (weights*c*r**2).sum()])


def geometry(out):
    raw = pd.read_csv(ROOT / "outputs_DeLaurier/right_wing_te_fit_poly5_gap50.csv")
    edge = np.r_[np.linspace(0, .05, 16), np.linspace(.05, .7, 201)[1:]]
    np.testing.assert_allclose(raw.x_mid_m, (edge[1:] + edge[:-1])/2, atol=1e-9)
    c = raw.c_m.to_numpy()
    base = moments(edge, c, c)
    ae = np.sort(np.r_[A[:, 0], .7])
    ac = np.interp(ae, *A.T)
    inner = moments(ae[:3], ac[:2], ac[1:3])
    outer = moments(ae[2:], ac[2:-1], ac[3:])
    total = inner + outer
    result = pd.DataFrame([base, inner, outer, total], columns=["S_m2", "J2_m4"])
    result.insert(0, "part", ["C0_700", "A0_700", "A700_750", "A0_750"])
    write(result, out / "moments.csv")
    print("inner fraction", (inner-base)/(total-base))
    e = np.linspace(0, .7, 11)
    mid = (e[:-1] + e[1:])/2
    ce = np.interp(e, raw.x_mid_m, c)
    cm = np.interp(mid, raw.x_mid_m, c)
    am = np.interp(mid, *A.T)
    width = np.hypot(.07, .25*np.diff(ce))
    projected = cm*.07/width
    stations = pd.DataFrame(dict(r_m=mid, C_m=cm, A_m=am, A_minus_C_m=am-cm,
                                 C_perp_m=projected, width_m=width, S_dr_m2=projected*.07,
                                 S_load_m2=projected*width, right_y_m=.056+mid*np.cos(.019391),
                                 right_z_m=mid*np.sin(.019391)))
    write(stations, out / "stations.csv")
    print(stations[["S_dr_m2", "S_load_m2"]].sum())
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    ax, frame, angle, speed = axes.flat
    ax.stairs(-c, edge, label="C (215 cells)", color="#006493")
    ax.plot(A[:, 0], -A[:, 1], "o-", label="A (aligned roots)", color="#c45220")
    ax.axvline(.7, ls=":", color="grey")
    ax.set(xlabel="Local r [m]", ylabel="Forward x [m]", title="Flat planform, LE at x = 0")
    ax.legend(fontsize=8)
    frame.set(xlim=(-.8, .8), ylim=(-.57, .24), xlabel="Right y [m]", ylabel="Forward x [m]",
              title="552 / FRD top view (+z into page)")
    for sign in [-1, 1]:
        y = sign*(.056+raw.x_mid_m*np.cos(.019391))
        frame.fill_between(y, -c, 0, color="#86bed6")
        frame.scatter(sign*.056, 0, color="black", s=15)
    frame.scatter([0, .00625], [0, -.13103], color="#c45220")
    frame.text(0, .04, "O", ha="center")
    frame.text(0, -.215, "G", ha="center")
    frame.scatter([-.15, 0, .15], [-.5365, -.5045, -.5365], marker="x", color="black")
    frame.set_aspect("equal")
    phi = np.linspace(0, 2*np.pi, 361)
    for a, color in [(False, "#006493"), (True, "#c45220")]:
        b, v, acc = motion(phi, a)
        name = "A" if a else "C"
        angle.plot(phi/2/np.pi, np.degrees(b), label=name, color=color)
        speed.plot(phi/2/np.pi, v, label=name+" first", color=color)
        speed.plot(phi/2/np.pi, acc, "--", label=name+" second", color=color)
        print(name, np.degrees(b.max()), v[0], acc[90])
    for ax, title, unit in [(angle, "Relative root angle", "deg"), (speed, "Phase derivatives", "rad basis")]:
        ax.set(title=title, xlabel="Drive cycles", ylabel=unit)
        ax.legend(fontsize=8, ncol=2)
    fig.savefig(out / "reference.png", dpi=150)
    plt.close(fig)


def support(out, local):
    days = pd.read_csv(Path(__file__).with_name("t01_days.csv"))
    days["date"] = days.day.map(lambda d: f"2026-09-{d:02}")
    if set(days.query("partition=='review'").day) != {27, 29}:
        raise ValueError("review lock")
    f = pd.read_csv(C0 / "train/flights.csv")
    if f.duplicated(["flight", "mode"]).any() or f.groupby("flight").date.nunique().max() != 1:
        raise ValueError("ambiguous C0 alias")
    if not set(f.date) <= DAYS.keys():
        raise ValueError("unregistered date")
    # No review motion columns in the coverage index.
    seg = pd.read_csv(C0 / "train/segments.csv", usecols=KEY + ["mode", "seconds", "beats"])
    level = pd.read_csv(C0 / "near_level.csv", usecols=KEY).drop_duplicates()
    if not level.date.map(DAYS).eq("dev").all():
        raise ValueError("unexpected review level segment")
    seg = seg.merge(level.assign(level=1), on=KEY, how="left", validate="m:1").fillna(0)
    seg["partition"] = seg.date.map(DAYS)
    for h in [1, 2, 3, 4, 5]:
        seg[f"ge{h}s"] = (seg.end_us-seg.start_us >= h*1_000_000).astype(int)
    seg["s2"] = seg.seconds*seg.ge2s
    keys = ["date", "flight", "mode"]
    agg = seg.groupby(keys)[["ge1s", "ge2s", "ge3s", "ge4s", "ge5s", "s2", "level"]].sum()
    f = f.merge(agg, on=keys, how="left", validate="1:1").fillna(0)
    f["partition"] = f.date.map(DAYS)
    f["wing"] = "unknown"
    f["use"] = np.where(f.partition.eq("review"), "coverage_only", "balance_summary_only")
    f["native"] = "unverified"
    write(f.sort_values(keys), out / "flights.csv")
    write(seg.sort_values(keys+["start_us"]), local / "balance.csv")
    for mode in ("strict", "near"):
        g = f[f["mode"] == mode].assign(any_run=lambda x: x.runs.gt(0), long=lambda x: x.ge2s.gt(0))
        counts = g.groupby("date").agg(dict(flight="size", any_run="sum", runs="sum", seconds="sum",
                                             ge1s="sum", ge2s="sum", long="sum", s2="sum", level="sum"))
        print(mode, counts.sum().to_dict())
        days = days.join(counts.add_prefix(mode+"_"), on="date")
        days[counts.add_prefix(mode+"_").columns] = days[counts.add_prefix(mode+"_").columns].fillna(0)
    write(days.drop(columns="day"), out / "coverage.csv")
    print(days.groupby("partition").sum(numeric_only=True).T)
    return seg


def observations(out, local, seg):
    # Published development-only level table and C1A four-segment aggregate.
    level = pd.read_csv(C0 / "near_level.csv").drop_duplicates(KEY)
    obs = pd.read_csv(Path(__file__).with_name("t01_c1a.csv"), usecols=KEY + [
        "source", "time", "dh", "integral", "deriv_integral", "delay_ms", "max_gap_ms", "reset"])
    z = level.merge(obs.query("source=='native' and time=='pub'").rename(columns={"dh": "position_dh"}),
                    on=KEY, validate="1:1")
    if len(z) != 4 or not z.date.map(DAYS).eq("dev").all():
        raise ValueError("C1A support mismatch")
    z["cu"], z["du"] = mix(z.left, z.right)
    fields = "beats tas frequency pitch roll p q r endpoint_dTAS_mps motor left right cu du rudder position_dh integral deriv_integral delay_ms max_gap_ms reset".split()
    write(z[KEY+fields].sort_values(KEY), out / "level.csv")
    print("vertical MAE", abs(z[["integral", "deriv_integral"]].sub(z.position_dh, axis=0)).mean())
    ab = z[z.flight == "3de9134406-1"].sort_values("start_us")
    print("gap/total us", ab.start_us.iloc[1]-ab.end_us.iloc[0], ab.end_us.iloc[1]-ab.start_us.iloc[0])
    print(ab[["pitch", "cu", "du", "motor", "rudder"]].diff().iloc[-1])
    # Only C0 segment means. Never use this table to select response windows.
    dev = seg.query("partition=='dev' and ge2s==1 and mode=='strict'")
    skip = seg.index[seg.partition.eq("review")]+1
    values = pd.read_csv(C0 / "train/segments.csv", skiprows=skip, usecols=KEY+["mode", "tas", "frequency"])
    dev = dev.merge(values, on=KEY+["mode"], validate="1:1")
    dist = []
    for point in [8.7, 9.25]:
        hz, s, d, rud = json.loads((C1 / f"{point}.json").read_text())["command"]
        _, _, left, right = decode(hz, s, d, rud)
        dev[f"dV_{point}"] = dev.tas-point
        dev[f"df_{point}"] = dev.frequency-hz
        for group, data in [("strict2", dev), ("level", dev.query("level==1"))]:
            v, freq = abs(data.tas-point), abs(data.frequency-hz)
            dist.append(dict(point=point, Hz=hz, left_rad=left, right_rad=right, group=group,
                             segments=len(data), min_abs_dV=v.min(), median_abs_dV=v.median(),
                             min_abs_df=freq.min(), median_abs_df=freq.median(),
                             dV_le_025=(v <= .25).sum(), both_025_010=((v <= .25) & (freq <= .1)).sum()))
    write(dev, local / "dev_distance.csv")
    write(pd.DataFrame(dist), out / "neighborhood.csv")


def bridge(out):
    # Only the three published development intervals, no native data.
    import csv
    with (C0 / "train/segments.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["date"] == "2026-09-13"
                and r["flight"] == "3de9134406-1" and int(r["start_us"]) >= 98734722
                and int(r["end_us"]) <= 104517960]
    data = pd.DataFrame(rows).astype({"start_us": int}).sort_values(["mode", "start_us"])
    strict = data.query("mode=='strict'").drop(columns="mode").reset_index(drop=True)
    other = data.query("mode=='near'").drop(columns="mode").reset_index(drop=True)
    if not strict.equals(other) or len(strict) != 3:
        raise ValueError("unexpected bridge")
    numeric = strict.drop(columns=["date", "flight"]).apply(pd.to_numeric)
    if not np.array_equal(numeric.start_us.values[1:], numeric.end_us.values[:-1]):
        raise ValueError("discontinuous bridge")
    numeric["cu"], numeric["du"] = mix(numeric.left, numeric.right)
    numeric.insert(0, "part", ["A", "between", "B"])
    write(numeric.drop(columns=["yaw_change", "dh", "dV"]), out / "bridge.csv")
    print(numeric.filter(regex="^endpoint").sum())


def main(out, local):
    local.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True, exist_ok=False)
    seg = support(out, local)
    observations(out, local, seg)
    bridge(out)
    geometry(out)
    # Header-only contracts distinguish inaccessible stages from observed zero counts.
    columns = {
        "events": "log segment date partition history_us t0_us end_us score_end_us version controller wing mode ref phase quality age_us gap_us bracket_us tick_delay_us labels mean rms share duration_us other reversal dV870 dV925 df match_key exclusion",
        "pairs": "partition date fold config phase event_a event_b background caliper distance prior_delta prior_slope_delta other_delta",
        "drift": "log segment date partition history_us t0_us horizon_us first_invalid_us reason",
    }
    for name, header in columns.items():
        write(pd.DataFrame(columns=header.split()), local / (name + ".csv"))
    with (out / "indices.csv").open("x") as stream:
        print("file,rows,sha256,status", file=stream)
        for path in sorted(local.glob("*.csv")):
            data = path.read_bytes()
            count = len(data.splitlines())-1
            status = "C0_summary" if count else "schema_only_unverified"
            print(path.name, count, hashlib.sha256(data).hexdigest(), status, sep=",", file=stream)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
