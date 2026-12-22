"""Offline C0 analysis. All comparison times in seconds, rates in rad/s."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with np.load(path) as z:
        return dict(z)


def end(valid):
    return int(np.flatnonzero(valid.any(1))[0] + 1) if valid.any() else len(valid) + 1


def frames(z, i):
    d = {}

    def add(names, x):
        d.update(zip(names.split(), x.T))

    add("x y z", z["position"][:, i])
    add("vx vy vz", z["velocity"][:, i])
    add("u v w", z["body_velocity"][:, i])
    add("p q r", z["omega"][:, i])
    add("roll pitch yaw", np.degrees(np.unwrap(z["euler"][:, i], axis=0)))
    add("wl wr rud left right", np.degrees(z["joint"][:, i]))
    add("dwl dwr", z["joint_velocity"][:, i, :2])
    d["nose"] = -d["pitch"]
    d["tas"] = np.linalg.norm(z["air"][:, i], axis=1)
    d["alpha"] = np.degrees(np.arctan2(-d["w"], d["u"]))
    d["f"] = z["frequency"][:, i]
    d["phase"] = np.unwrap(z["phase"][:, i].astype(float))
    if "parts" in z:
        add("cx cy cz", z["system_com"][:, i])
        add("px py pz", z["momentum"][:, i])
        for label, x in zip(
            ["L", "R", "tail", "body", "all"], [*z["parts"][:, i].transpose(1, 0, 2), z["total"][:, i]]
        ):
            add(
                " ".join(label + s for s in ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]),
                np.vstack((x, np.full(6, np.nan))),
            )
    return pd.DataFrame(d, index=z["t"][:, i]).astype(float)


def times(d):
    phase = d.phase.to_numpy() - d.phase.iloc[0]
    assert np.all(np.diff(phase) > 0)
    return np.interp(np.arange(int(phase[-1] / (2 * np.pi)) + 1) * 2 * np.pi, phase, d.index)


def at(d, t):
    if t < d.index[0] or t > d.index[-1]:
        raise ValueError("outside physical support")
    i = d.index.searchsorted(t)
    if d.index[i] == t:
        return d.iloc[i]
    return d.iloc[i - 1] + (d.iloc[i] - d.iloc[i - 1]) * (
        (t - d.index[i - 1]) / (d.index[i] - d.index[i - 1])
    )


def mean(d, a, b):
    s = d[(d.index > a) & (d.index < b)]
    return pd.Series(
        trapezoid(np.vstack([at(d, a), s, at(d, b)]), np.r_[a, s.index, b], axis=0) / (b - a), index=d.columns
    )


limits = {
    k: v
    for keys, v in [
        ("y z", 0.05),
        ("vx vy vz u v w p q r", 0.15),
        ("roll pitch yaw", 1),
        ("f", 0.01),
        ("wl wr", 0.1),
        ("dwl dwr", 0.05),
        ("rud left right", 0.2),
    ]
    for k in keys.split()
}


def beats(d, cut):
    ts = times(d)
    rows = []
    for k, (a, b) in enumerate(zip(ts, ts[1:]), 1):
        e = at(d, b)
        change = e - at(d, a)
        fail = ",".join(c for c, x in limits.items() if abs(change[c]) > x)
        rows.append(
            dict(
                beat=k,
                t=b,
                valid=b < cut,
                fail=fail,
                drive=1 / (b - a),
                **e.add_prefix("end_"),
                **change.add_prefix("d_"),
                **mean(d, a, b).add_prefix("avg_")
            )
        )
    return pd.DataFrame(rows).set_index("beat")


def event(condition, t):
    ids = np.flatnonzero(condition)
    return t[ids[0]] if len(ids) else np.nan


def crossings(z, i):
    x = z["joint"][:, i, 0].astype(float)
    idx = np.flatnonzero((x[:-1] <= 0) & (x[1:] > 0))
    return (idx - x[idx] / (x[idx + 1] - x[idx])) / 480


def maximum(v):
    return float(np.max(np.abs(v)))


def main(folder):
    out = folder / "review"
    out.mkdir(exist_ok=True)
    meta = json.loads((folder / "fixed/plant.json").read_text())
    old = read(
        Path(__file__).resolve().parents[2]
        / "logs/control_aero_3d/periodic_trim_lateral_v1/I3D_refined/sustain_best.npz"
    )
    a, b, p, r = [read(folder / "fixed" / (k + ".npz")) for k in ("long", "eight", "pulse", "repeat")]
    pre = read(folder / "before/pulse.npz")
    base = read(folder / "before/eight.npz")
    n = end(a["flags"][:, 0])
    cut = (n + 1) / 480 if n == len(a["t"]) else n / 480
    d = frames(a, 0)
    tab = beats(d, cut)
    tab.to_csv(out / "beats.csv")
    print("cut", cut, d.iloc[[n - 1, n, -1], :12].to_string())
    print(tab.loc[:8, ["t", "d_y", "d_z", "end_nose", "avg_nose", "avg_vx", "avg_vz", "fail"]].to_string())
    print("max", tab.loc[4:8, ["d_" + k for k in limits]].abs().max().to_dict())
    print(
        tab.loc[9:, ["t", "d_y", "d_z", "avg_roll", "avg_yaw", "avg_vy", "avg_vz", "fail"]]
        .iloc[np.r_[0:9, 11:29:3]]
        .to_string()
    )
    comp = []
    for name, z in [("archive", old), ("before", base), ("repeat", r), ("long", a)]:
        m = beats(frames(z, 0).iloc[: len(b["t"])], cut)
        for k in m.index:
            for c in m.columns.drop(["fail", "valid"]):
                comp.append((name, k, c, m.loc[k, c], tab.loc[k, c], tab.loc[k, c] - m.loc[k, c]))
        for c in [
            "velocity",
            "position",
            "omega",
            "euler",
            "joint",
            "joint_velocity",
            "frequency",
            "phase",
            "quat",
        ]:
            j = min(len(b[c]), len(z[c]))
            comp.append((name, 0, c, np.nan, np.nan, maximum(b[c][:j, 0] - z[c][:j, 0])))
    pd.DataFrame(
        comp, columns=["reference", "beat", "field", "reference_value", "current", "difference"]
    ).to_csv(out / "comparison.csv", index=False)
    print("same-time", [(x[0], x[2], x[-1]) for x in comp if x[1] == 0 and x[-1]])
    mass = sum(meta["mass"])
    impulse = np.cumsum(a["force_world"][:, 0].astype(float) + mass * np.array(meta["gravity"]), axis=0) / 480
    dp = a["momentum"][1:, 0] - a["momentum"][0, 0]
    pd.DataFrame(
        np.c_[d.index[1:], dp, impulse, dp - impulse], columns="t dPx dPy dPz Jx Jy Jz ex ey ez".split()
    ).to_csv(out / "impulse.csv", index=False)
    print("impulse", dp[n - 1], impulse[n - 1], dp[-1], impulse[-1], abs(dp - impulse).max(0))
    print("valid", n, "events", a["flags"][:, 0].sum(0))
    cases = meta["cases"]
    k = int(p["onset"]) * 8
    t0 = k / 480
    labels = ["f", "s", "d", "r"]
    amplitudes = [0.2, 2, 2, 2]
    assert k == 392
    print("third/t0", times(d)[3], t0)
    summary = []
    for group, z in [("before", pre), ("pulse", p), ("long", a), ("eight", b), ("repeat", r)]:
        for key, val in dict(
            gamma=z["gamma"],
            induced_norm=np.linalg.norm(z["induced"], axis=-1),
            condition=z["condition"],
            residual=abs(z["residual"]),
            F_error=abs(z["parts"].sum(2) - z["total"])[:, :, :3],
            M_error=abs(z["parts"].sum(2) - z["total"])[:, :, 3:],
            station_error=abs(z["section_sum"] - z["parts"][:, :, :2]),
            twist_error=abs(z["twist"] - z["analytic"]),
            flap_error=abs(z["flap"] - z["analytic"]),
            qdd_error=abs(z["qdd"] - z["qdd_expected"]),
        ).items():
            summary.append((group, key, val.min(), np.median(val), val.max()))
    pd.DataFrame(summary, columns=["run", "metric", "min", "median", "max"]).to_csv(
        out / "checks.csv", index=False
    )
    print(
        "pre/dup",
        [
            (c, maximum(p[c][:k, :10] - p[c][:k, :1]), maximum(p[c][:, 1] - p[c][:, 0]))
            for c in ("velocity", "position", "euler", "omega", "joint", "parts", "phase")
        ],
    )
    print(
        "matched",
        max(
            maximum(p[c][:k] - a[c][:k])
            for c in ("position", "velocity", "euler", "omega", "joint", "parts", "phase")
        ),
    )
    pd.DataFrame(
        [
            dict(
                run=group,
                slot=i,
                **{
                    reason: event(z["flags"][:, i, j], z["t"][1:, i])
                    for j, reason in enumerate(meta["reasons"])
                }
            )
            for group, z in [("long", a), ("pulse", p), ("eight", b), ("repeat", r)]
            for i in range(17)
        ]
    ).to_csv(out / "termination.csv", index=False)
    pd.DataFrame(
        [
            dict(
                case=cases[i],
                t_start=(len(p["parts"]) - 1) / 480,
                **{
                    part + axis: float(x)
                    for part, v in zip(
                        ["L", "R", "tail", "body"], p["parts"][-1, i] - a["parts"][len(p["parts"]) - 1, i]
                    )
                    for axis, x in zip("Fx Fy Fz Mx My Mz".split(), v)
                }
            )
            for i in range(10)
        ]
    ).to_csv(out / "last_applied.csv", index=False)
    for i in (2, 3):
        am = pre["am_current"][:, i] - pre["am"][:, i]
        print(
            "before-after",
            i,
            abs(am).max((0, 1)),
            [
                (c, maximum(p[c][:, i] - pre[c][:, i]))
                for c in ("position", "velocity", "omega", "euler", "total")
            ],
        )
        pd.DataFrame(
            dict(
                t=pre["t"][:-1, i],
                analytic=pre["analytic"][:, i],
                flap=pre["flap"][:, i],
                twist=pre["twist"][:, i],
                fixed=p["twist"][:, i],
                current_qdd=pre["qdd"][:, i],
                **{
                    side + c: am[:, j, l]
                    for j, side in enumerate("LR")
                    for l, c in enumerate("Fx Fy Fz Mx My Mz".split())
                }
            )
        ).to_csv(out / ("timing_" + cases[i] + ".csv"), index=False)
    mechanical = []
    for i in range(10):
        ts = crossings(p, i)
        for l, h in zip(ts, ts[1:]):
            mechanical.append(
                [
                    cases[i],
                    l,
                    h,
                    1 / (h - l),
                    (
                        np.interp(h, d.index[: len(p["phase"])], p["phase"][:, i])
                        - np.interp(l, d.index[: len(p["phase"])], p["phase"][:, i])
                    )
                    / (2 * np.pi * (h - l)),
                ]
            )
    pd.DataFrame(mechanical, columns=["case", "start", "end", "joint_Hz", "drive_Hz"]).to_csv(
        out / "mechanical.csv", index=False
    )
    print("mechanical", maximum(np.array([x[3] - x[4] for x in mechanical])))
    frames0 = [frames(p, i) for i in range(10)]
    pairs = [frames(a, i).iloc[: len(p["t"])] for i in range(10)]
    delta = [x - y for x, y in zip(frames0, pairs)]
    eps = (frames0[1] - frames0[0]).abs().max() * 3
    eps = eps.clip(lower=1e-6)
    t = delta[0].index.to_numpy() - t0
    per = np.interp(2 * np.pi, d.phase.iloc[k:] - d.phase.iloc[k], d.index[k:]) - t0
    rows = []
    peaks = []
    events = []
    fig, axes = plt.subplots(4, 3, figsize=(14, 10), sharex=True)
    fig2, ax2 = plt.subplots(4, 3, figsize=(14, 10), sharex=True)
    fig3, ax3 = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for channel, (label, amp) in enumerate(zip(labels, amplitudes)):
        ia = 2 + 2 * channel
        ib = ia + 1
        for i, col in [(ia, "#b55217"), (ib, "#006d82")]:
            x = delta[i]
            step = frames0[i]
            limit = min(end(p["flags"][:, i]), end(a["flags"][:, i]), len(t))
            assert limit == len(t)
            for stage, lo, hi in [("pulse", 0, 0.5), ("recovery", 0.5, 1.5)]:
                for c in x:
                    sel = (t >= lo - 1e-10) & (t <= hi + 1e-10)
                    y = x[c].values
                    idx = np.nanargmax(np.where(sel, abs(y), np.nan))
                    peaks.append(
                        (cases[i], stage, c, y[idx], t[idx], eps[c], event(sel & (abs(y) > eps[c]), t))
                    )
            drives = ["f", "left", "left", "rud"]
            j = [0, 2, 2, 1][channel]
            req = p["decoded"][:, i, j] * (1 if j == 0 else 180 / np.pi)
            track = step[drives[channel]].values
            mid = t[:-1]
            sign = "+" if i == ia else "-"
            act = axes[channel, 0]
            act.step(mid, req, where="post", ls="--", lw=1, color=col)
            if not j:
                act.step(mid, p["governor"][:, i], where="post", ls=":", color=col)
            act.plot(t, track, color=col, label=sign)
            if j == 2:
                act.plot(t, step.right, ls="-.", color=col)
            sel = (t >= 0) & (t < 0.5)
            settle = event(sel & (abs(track - req[k]) <= amp * 0.02), t)
            rec = event((t >= 0.5) & (abs(track - req[-1]) <= amp * 0.02), t)
            events.append(
                dict(
                    case=cases[i],
                    t0=t0,
                    settle=settle,
                    recovered=rec - 0.5,
                    peak_error=maximum(track[k:-1] - req[k:]),
                    end_error=track[k + 240] - req[k],
                    actual=event(abs(x[drives[channel]]) > eps[drives[channel]], t),
                    load=event((x.filter(regex="^all").abs() > eps.filter(regex="^all")).any(axis=1), t),
                    rate=event((x[["p", "q", "r"]].abs() > eps[["p", "q", "r"]]).any(axis=1), t),
                    clipped=p["clipped"][:, i].any(),
                    gov_steps=p["limited"][:, i].sum(),
                )
            )
            for axis, c in zip(
                axes[channel, 1:], ["allFz", ["allMy", "tailMy", "tailMx", "tailMz"][channel]]
            ):
                axis.plot(t, x[c], color=col, lw=1)
                axis.set_ylabel(c + (" N" if "F" in c else " Nm"))
            for axis, keys in zip(ax2[channel], ["x y z", "roll pitch yaw", "p q r"]):
                for c, color in zip(keys.split(), ["#953715", "#087589", "#513999"]):
                    axis.plot(
                        t, x[c], color=color, ls="-" if i == ia else "--", lw=1, label=c if i == ia else None
                    )
            if not j:
                for axis, c in zip(ax3.flat, ["vz", "nose", "q", "allFz"]):
                    axis.plot(t, x[c], color=col, lw=1)
                    phase = step.phase.to_numpy() - step.phase.iloc[k]
                    target = pairs[i].phase.to_numpy() - pairs[i].phase.iloc[k]
                    y = np.interp(target, phase, step[c], left=np.nan, right=np.nan) - pairs[i][c]
                    axis.plot(t, y, color=col, ls="--", lw=1)
                    axis.set_ylabel(c)
        axes[channel, 0].set_ylabel(label + " " + ["Hz", "L/R deg", "L/R deg", "rud deg"][channel])
        ax2[channel, 0].set_ylabel(label + " | m")
        ax2[channel, 1].set_ylabel("deg")
        ax2[channel, 2].set_ylabel("rad/s")
        for when, dt in [
            ("early", 0.05),
            ("beat", per),
            ("mean_beat", per),
            ("off", 0.5),
            ("recovery", 1.0),
            ("end", 1.5),
        ]:
            for basis in ["time", "phase"] if channel == 0 and when != "mean_beat" else ["time"]:
                vals = []
                for i in [ia, ib]:
                    h = t0 + dt
                    if basis == "phase":
                        inc = at(pairs[i], h).phase - pairs[i].phase.iloc[k]
                        ph = frames0[i].phase - frames0[i].phase.iloc[k]
                        h = np.interp(inc, ph, frames0[i].index, right=np.nan)
                    if np.isnan(h):
                        y = delta[i].iloc[0] * np.nan
                    elif when == "mean_beat":
                        y = mean(delta[i], t0, h)
                    else:
                        y = at(frames0[i], h) - at(pairs[i], t0 + dt)
                    vals.append((y, h - t0))
                for typ, (y, h) in zip(
                    ["plus", "minus", "central"], [*vals, ((vals[0][0] - vals[1][0]) / (2 * amp), np.nan)]
                ):
                    rows.append(
                        dict(
                            channel=label,
                            amplitude=amp,
                            basis=basis,
                            when=when,
                            kind=typ,
                            base_dt=dt,
                            elapsed=h,
                            **y
                        )
                    )
    pd.DataFrame(rows).to_csv(out / "response.csv", index=False)
    pd.DataFrame(peaks, columns="case stage field peak dt threshold onset".split()).to_csv(
        out / "peaks.csv", index=False
    )
    print(pd.DataFrame(events).to_string(index=False))
    pd.DataFrame(events).to_csv(out / "events.csv", index=False)
    for figure, axes0, title, name in [
        (
            fig,
            axes,
            "Requested (dashed), governed (dotted), actual (R dash-dot) | orange +, teal - | load increments",
            "execution",
        ),
        (fig2, ax2, "Matched change | solid +, dashed - | world position, FLU Euler, body rates", "motion"),
        (
            fig3,
            ax3,
            "Frequency +/-0.2 Hz | solid equal time, dashed equal phase | vz m/s, nose deg, q rad/s, Fz N",
            "phase",
        ),
    ]:
        for ax in axes0.flat:
            ax.axvspan(0, 0.5, color="grey", alpha=0.09)
            ax.grid(alpha=0.2)
            ax.set_xlim(-0.05, 1.5)
        for ax in axes0[-1]:
            ax.set_xlabel("baseline s from onset")
        if figure == fig2:
            for ax in axes0[0]:
                ax.legend(ncol=3, fontsize=8)
        figure.suptitle(title)
        figure.tight_layout()
        figure.savefig(out / (name + ".png"), dpi=140)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    for ax, key, unit in zip(axes.flat, ["z", "y", "nose", "yaw"], ["m", "m", "deg", "deg"]):
        ax.plot(d.index, d[key], color="#74868c", lw=0.6)
        ax.plot(tab.t, tab["avg_" + key], ".-", color="#c44e11", lw=1)
        ax.axvline(cut, ls="--", color="#982c21")
        ax.axvspan(0, tab.t[8], alpha=0.12, color="#006d82")
        ax.set(xlabel="s", ylabel=key + " " + unit)
        ax.grid(alpha=0.2)
    fig.suptitle("Free flight | shaded first 8 beats, orange cycle means, dashed task boundary")
    fig.tight_layout()
    fig.savefig(out / "drift.png", dpi=140)
    np.savez_compressed(
        out / "key.npz",
        **{
            "pulse_" + c: p[c][:, :10]
            for c in [
                "t",
                "request",
                "target",
                "governor",
                "joint",
                "frequency",
                "phase",
                "position",
                "velocity",
                "euler",
                "omega",
                "parts",
                "flags",
            ]
        },
        **{
            "long_" + c: a[c][:, 0]
            for c in [
                "t",
                "phase",
                "position",
                "velocity",
                "omega",
                "euler",
                "flags",
                "momentum",
                "force_world",
            ]
        }
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
