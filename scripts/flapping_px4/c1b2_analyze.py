"""C1B.2. Preserve failures and compute both horizons from one raw run."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from c1a_math import ROOT, first, sections, command
from c1b_analyze import cycles, servo, state, score, rms, EVENTS, plt
from c1b2 import initial, Cascade, BANDS, CASES, DWELL, MODES, reference

KEYS = ["y", "yaw", "track"]
COLS = ["avg_" + k for k in KEYS]


def recovery(t, values):
    bad = np.flatnonzero(np.any(np.abs(values) > BANDS, axis=1))
    i = bad[-1]+1 if len(bad) else 0
    return t[i] if i < len(t) and t[-1]-t[i] >= DWELL else np.nan


def tracking(table, stop):
    t = table.t.to_numpy()
    values = table[COLS].to_numpy()
    result = dict(recovery=np.nan if stop else recovery(t, values), beat_end=t[-1])
    for key, v in zip(KEYS, values.T):
        tail = t > (t[-1] if stop else 30)-5
        slope, intercept = np.polyfit(t[tail], v[tail], 1)
        residual = v[tail] - slope*t[tail] - intercept
        result.update({key+"_bias":v[tail].mean(), key+"_rms":rms(v[tail]),
                       key+"_peak":max(abs(v[tail])), key+"_trend":slope,
                       key+"_detrended_pp":np.ptp(residual)})
    # Opposite excursion after first significant departure.
    y = values[:, 0]
    large = np.flatnonzero(abs(y) > .01)
    result["opposite_y"] = max(0., max(-np.sign(y[large[0]])*y[large[0]:])) if len(large) else 0.
    for start in (10, 20):
        win = (t > start) & (t <= start+10)
        result[f"pp_y_{start}"] = np.ptp(y[win]) if t[-1] >= start+9.7 else np.nan
    return result


def verify(path, z, v, mode):
    batch, offset = initial(v)
    f = batch[0, 9]
    ref = reference(ROOT/"logs/c1a_1222", v, f)
    cfg = json.loads((path/"start.json").read_text())
    assert cfg["ref_rad"] == ref and cfg["cases"] == CASES and cfg["mode"] == mode
    assert cfg["old_timeout"] == 719 and cfg["timeout"] == 1859
    assert z["flags"].shape == (14400, len(CASES), len(EVENTS))
    assert not z["flags"][:, :, EVENTS.index("timeout")].any()
    np.testing.assert_array_equal(z["flags"][7::8, :, EVENTS.index("cross_track")],
                                  abs(z["position"][8::8, :, 1]) > 3)
    np.testing.assert_allclose(z["position"][0], np.array([np.zeros(len(batch)), offset,
                                                          np.full(len(batch), 20)]).T, atol=1e-6)
    for key, target in [("velocity", batch[:, :3]), ("euler", np.radians(batch[:, 3:6])),
                        ("omega", batch[:, 6:9]), ("phase", 0), ("wind", 0)]:
        np.testing.assert_allclose(z[key][0], target, atol=2e-6)
    b = z["body_velocity"][0]
    np.testing.assert_allclose(b[3:9]-b[0], [[0,.1,0],[0,-.1,0]]+[[0,0,0]]*4, atol=4e-6)
    assert not z["wind"].any()
    np.testing.assert_allclose(z["frequency"], f, atol=1e-6)
    for k, target in [(0, f), (1, command(batch[0])[3])]:
        np.testing.assert_allclose(z["target"][:, :, k], target, atol=1e-6)
    np.testing.assert_allclose(z["target"][:, :, 2:].mean(2), command(batch[0])[1], atol=1e-6)
    law = Cascade(mode, v, f, ref)
    replay = [law.step({k:z[k][j] for k in ("euler","omega","velocity","position")})
              for j in range(0,14400,8)]
    delta, bank = np.array(replay).transpose(1,0,2)
    np.testing.assert_array_equal(bank, z["bank"])
    d = np.float32(command(batch[0])[2]) + delta
    np.testing.assert_allclose(z["request"][:,:,2], d.repeat(8,axis=0), atol=5e-9)
    return np.degrees(ref)


def evaluate(root, v, mode, traces, scores, metrics):
    path = root/f"{v}-{mode}"
    assert (path/"DONE").exists()
    with np.load(path/"run.npz") as raw:
        z = dict(raw)
    ref = verify(path, z, v, mode)
    for i, case in enumerate(CASES):
        ident = dict(speed=v, mode=mode, case=case)
        full = state(z, i)
        for horizon in (10,30):
            flags = z["flags"][:480*horizon, i]
            stop = first(flags)
            n = stop-1 if stop else len(flags)
            y = full[:n+1]
            table = cycles(y, sections(z["phase"][:n+1, i]))
            s = score(table, y, v, stop)
            del s["closure"]
            event = "+".join(np.array(EVENTS)[flags[stop-1]]) if stop else "none"
            timeout = horizon == 30 and n >= 719*8
            scores.append(dict(**ident, horizon=horizon, ref_deg=ref, **s, **servo(z,i,n),
                               original_event="timeout" if timeout else event,
                               original_valid=(719*8-1)/480 if timeout else n/480,
                               original_passed=not timeout and s["hold"] and s["safety"],
                               passed=s["hold"] and s["safety"], valid=n/480,
                               event_s=stop/480 if stop else np.nan,
                               event=event,
                               event_y=full[stop,1] if stop else np.nan,
                               y_end=y[-1,1], yaw_end=y[-1,8], track_end=y[-1,17]))
        traces[v,mode,case] = table
        bank = np.degrees(z["bank"][:(n+7)//8,i])
        metrics.append(dict(**ident, **tracking(table,stop), valid=n/480,
                            bank_peak=max(abs(bank)), bank_rms=rms(bank),
                            bank_limit=np.mean(abs(bank)>=3-1e-7),
                            d_rms=rms(np.degrees(z["request"][:n,i,2]-z["request"][0,i,2])),
                            initial_y=y[0,1], initial_roll=y[0,6], initial_yaw=y[0,8],
                            initial_v=y[0,13], initial_track=y[0,17]))


def isolate(scores):
    old = pd.read_csv(ROOT/"docs/audits/2026-12-24-c1b1/scores.csv")
    rows = []
    for v, name in [(8.7,"diff"),(9.25,"transfer")]:
        for label, data in [("B1",old[old["mode"]==name]),
                            ("inner",scores.query("speed==@v and mode=='inner' and horizon==10"))]:
            data = data.set_index("case")
            for case in CASES[:5]+["roll_mean","side_mean"]:
                r = (data.loc[[case[:-5]+s for s in "+-"]].mean(numeric_only=True)
                     if case.endswith("_mean") else data.loc[case])
                row = dict(speed=v, mode=label, case=case)
                for k in ["y_end","yaw_end","last_yaw_rate","y_peak"]:
                    row[k] = r[k]
                    row["relative_"+k] = r[k]-data.loc["base",k]
                rows.append(row)
    return pd.DataFrame(rows)


def common(traces):
    rows = []
    for v in (8.7,9.25):
        for kind in ["roll","side","yaw","y"]:
            names = ["base",kind+"+",kind+"-"]
            n = min(len(traces[v,m,k]) for m in MODES for k in names)
            for mode in MODES:
                base, plus, minus = [traces[v,mode,k].iloc[:n] for k in names]
                for table in (plus, minus):
                    np.testing.assert_allclose(table.t, base.t, atol=1e-6)
                row = dict(speed=v, mode=mode, pair=kind, seconds=base.t.iloc[-1])
                for key in COLS:
                    odd = (plus[key]-minus[key])/2
                    row[key+"_odd_peak"] = abs(odd).max()
                    row[key+"_odd_end"] = odd.iloc[-1]
                    row[key+"_center_end"] = (plus[key].iloc[-1]+minus[key].iloc[-1])/2
                    row[key+"_center_minus_base"] = row[key+"_center_end"]-base[key].iloc[-1]
                rows.append(row)
    return pd.DataFrame(rows)


def plot(traces, out, v):
    fig, axes = plt.subplots(3,3,figsize=(12,7),sharex=True,layout="constrained")
    for col, mode in enumerate(MODES):
        axes[0,col].set_title(["PD", "Heading + PD","Course & offset + PD"][col])
        for j, key in enumerate(COLS):
            ax = axes[j,col]
            ax.axhspan(-BANDS[j], BANDS[j], color="#e1f3e8")
            if j == 0:
                for limit in (-1,1):
                    ax.axhline(limit, ls=":", color=".45")
            for i, case in enumerate(CASES):
                t = traces[v,mode,case]
                ax.plot(t.t,t[key],color=["black","#b34e00","#718f21","#3755bf","#b43c95"][(i+1)//2],
                        ls="--" if case.endswith("-") else "-",lw=1.3,label=case)
            ax.grid(alpha=.2)
            if col==0:
                ax.set_ylabel(["Offset (m)","Heading (deg)","Course (deg)"][j])
            if j==2:
                ax.set_xlabel("Time (s)")
            if j and col==2:
                ax.set_ylim(-2.25,2.25)
    axes[0,0].legend(ncol=3,fontsize=7,loc="upper left")
    fig.suptitle(f"{v:.2f} m/s   |   Complete beat means   |   Green = recovery band")
    fig.savefig(out/f"flight_{v}.png", dpi=145)
    plt.close(fig)


def main(root):
    traces, scores, metrics = {}, [], []
    out = root/"tables"
    out.mkdir()
    for v in (8.7,9.25):
        for mode in MODES:
            evaluate(root,v,mode,traces,scores,metrics)
        plot(traces,out,v)
    scores = pd.DataFrame(scores)
    for name, data in [("scores",scores), ("tracking",pd.DataFrame(metrics)),
                       ("reference",isolate(scores)), ("pairs",common(traces))]:
        data.to_csv(out/f"{name}.csv",index=False,float_format="%.8g")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
