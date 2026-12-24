"""Offline only. Censor all channels before first event. Use C1A cycle and score definitions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from c1a_analyze import state, score, rms, CASES, EVENTS, NAMES
from c1a_math import average, first, sections, point

FIELDS = "roll p r dyaw v yaw y".split()
BANDS = np.array([.05, .1, .1, .03])


def cycles(y, edges):
    rows = []
    for a, b in zip(edges, edges[1:]):
        row = dict(t=b / 480, closed=False)
        row.update(zip(("avg_" + k for k in NAMES), average(y, a, b)))
        row.update(zip(("end_" + k for k in NAMES), point(y, b)))
        row["dyaw"] = row["end_yaw"] - point(y, a)[8]
        rows.append(row)
    return pd.DataFrame(rows)


def response(table):
    return np.column_stack([table.avg_roll, np.degrees(table.avg_p), np.degrees(table.avg_r),
                            table.dyaw, table.avg_v, table.end_yaw, table.end_y])


def recovered(d, t):
    outside = np.any(abs(d[:, :4]) > BANDS, axis=1)
    start = np.flatnonzero(outside)[-1] + 1 if outside.any() else 0
    return t[start] if start + 5 <= len(t) else np.nan


def summarize(d, t, ident, window):
    n = len(t)
    row = dict(**ident, window=window, beats=n, end=t[-1], recovery=recovered(d, t))
    for name, col in zip(FIELDS, d.T):
        row["peak_" + name] = max(abs(col))
        row["early_" + name] = rms(col[:5])
        row["mid_" + name] = rms(col[n//2-2:n//2+3])
        row["late_" + name] = rms(col[-5:])
        row["final_" + name] = col[-1]
    return row


def servo(z, i, n):
    row = dict(clip=z["clipped"][:n, i].any(axis=1).mean())
    for j, k in enumerate(["rud", "left", "right"]):
        angle = np.degrees(z["joint"][:n+1, i, j+2])
        rate = np.degrees(z["joint_velocity"][:n+1, i, j+2])
        target = np.degrees(z["target"][:n:8, i, j+1])
        row.update({k + "_min":min(angle), k + "_max":max(angle), k + "_speed":max(abs(rate)),
                    k + "_step_rms":rms(np.diff(target)), k + "_late_speed_rms":rms(rate[-480:])})
    return row


def read(path):
    with np.load(path) as f:
        return {k:f[k] for k in ("velocity body_velocity quat position omega system_com momentum frequency "
                                  "joint joint_velocity governed throttle phase flags clipped target").split()}


def evaluate(root, archive, speed, modes):
    tag = round(speed*100)
    baseline = read(archive / f"baseline{tag}/run_{speed}.npz")
    scores, metrics, traces = [], [], []
    common = {}
    for mode in modes:
        path = archive / f"trial{tag}/run_{speed}.npz" if mode == "open" else root / mode / "run.npz"
        z = read(path)
        for i, case in enumerate(CASES):
            ident = dict(speed=speed, mode=mode, case=case)
            flags = z["flags"][:, i]
            stop = first(flags)
            n = stop - 1 if stop else len(flags)
            assert len(flags) == 4800
            y = state(z, i)[:n+1]
            edges = sections(z["phase"][:n+1, i])
            table = cycles(y, edges)
            s = score(table, y, speed, stop)
            del s["closure"]
            scores.append(dict(**ident, **s, **servo(z, i, n), passed=s["hold"] and s["safety"],
                               event="+".join(np.array(EVENTS)[flags[stop-1]]) if stop else "none",
                               valid=n/480, yaw_end=y[-1, 8], y_end=y[-1, 1]))
            ref, j = (baseline, i) if mode == "open" else (z, 0)
            assert not ref["flags"][:n, j].any()
            np.testing.assert_allclose(ref["phase"][:n+1, j], z["phase"][:n+1, i], atol=1e-6)
            if mode != "open":
                request = z["target"][:n, i]
                assert np.ptp(request[:, 0]) < 1e-6
                assert np.ptp(request[:, 2]+request[:, 3]) < 1e-6
                if mode != "coord":
                    assert np.ptp(request[:, 1]) < 1e-6
            reference = state(ref, j)[:n+1]
            last = slice(int(np.ceil(edges[-6])), int(edges[-1])+1)
            for col, key in [(6, "roll"), (9, "p"), (11, "r")]:
                gain = 1 if col == 6 else 180/np.pi
                nominal = reference[last, col]
                scores[-1]["wave_" + key] = rms(y[last, col]-nominal)*gain
                scores[-1]["abs_" + key] = rms(y[last, col])*gain
            d = response(table) - response(cycles(reference, edges))
            t = table.t.to_numpy()
            common[case] = min(common.get(case, len(t)), len(t))
            traces.append((ident, t, d, response(table)))
    for ident, t, d, absolute in traces:
        m = common[ident["case"]]
        metrics.append(summarize(d[:m], t[:m], ident, "common"))
        metrics.append(summarize(d, t, ident, "valid"))
    return pd.DataFrame(scores), pd.DataFrame(metrics), traces


def pulses(root):
    z = read(root/"probe/run.npz")
    assert not z["flags"].any()
    rows = []
    for i in (2, 4, 6, 8):
        start = 64 if i >= 6 else 0
        odd = (state(z, i)-state(z, i+1))/2
        for step in (1, 8, 18, 32, 62, 66, 100, 136, 200, 266, 400, 666, 1065):
            a = odd[start+step]
            rows.append(dict(channel="diff" if i in (2, 6) else "rud", start=start/480,
                             phase=z["phase"][start, i], elapsed=step/480,
                             rud=a[29], left=a[30], right=a[31], roll=a[6], yaw=a[8],
                             p=np.degrees(a[9]), r=np.degrees(a[11])))
    return pd.DataFrame(rows)


def plot(traces, speed, dest):
    fig, axes = plt.subplots(4, 2, figsize=(10, 9), sharex=True, layout="constrained")
    for ident, t, d, _ in traces:
        if ident["case"] not in ("roll+", "side+"):
            continue
        col = int(ident["case"] == "side+")
        for ax, j in zip(axes[:, col], (0, 3, 5, 6)):
            ax.plot(t, d[:, j], ".-", ms=3, label=ident["mode"])
            ax.grid(alpha=.25)
            ax.axhline(0, lw=.5, color="k")
    for ax, title in zip(axes[0], ("Initial roll +0.5 deg", "Initial body v +0.10 m/s")):
        ax.set_title(title)
    for ax, label in zip(axes[:, 0], ("Mean roll (deg)", "Yaw increment (deg/beat)", "Yaw (deg)", "Cross-track (m)")):
        ax.set_ylabel(label)
    for ax in axes[-1]:
        ax.set_xlabel("Complete beat end (s)")
    axes[0, 0].legend()
    fig.suptitle(f"{speed:.2f} m/s | differences from nominal, censored at first event")
    fig.savefig(dest / f"response_{speed}.png", dpi=145)
    plt.close(fig)


def main(root, archive):
    dest = root/"tables"
    dest.mkdir()
    pulses(root).to_csv(dest/"pulses.csv", index=False, float_format="%.7g")
    scores, metrics = [], []
    for speed, modes in [(8.7, ["open", "diff", "coord"]), (9.25, ["open", "transfer"])]:
        s, m, traces = evaluate(root, archive, speed, modes)
        scores.append(s)
        metrics.append(m)
        plot(traces, speed, dest)
    for name, frames in [("scores", scores), ("response", metrics)]:
        pd.concat(frames).to_csv(dest/f"{name}.csv", index=False, float_format="%.7g")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
