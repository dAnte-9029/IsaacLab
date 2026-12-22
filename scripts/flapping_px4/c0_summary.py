"""Compact review tables from simulation and train-only aggregates."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

r = Path(sys.argv[1])
o = r / "review"
g = pd.read_csv(r / "train/segments.csv")
candidates = g.query(
    "seconds>=2 and abs(endpoint_yaw_deg)<5 and abs(endpoint_dh_m)<.3 and abs(endpoint_dV_mps)<.5 and abs(endpoint_dTAS_mps)<.5 and abs(climb)<.15"
)
candidates.to_csv(o / "near_level.csv", index=False)
w = pd.read_csv(r / "train/flights.csv")
f = w.query("mode=='strict'").sort_values(["date", "longest"])
b = pd.read_csv(r / "train/train_beats.csv")
rep = candidates.query("mode=='strict'").sort_values("endpoint_yaw_deg", key=lambda x: x.abs()).iloc[0]
x = b[(b.flight == rep.flight) & (b.run_start == rep.start_us)]
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
ax[0, 0].bar(np.arange(len(f)), f.longest, color=np.where(f.longest >= 2, "#037682", "#92a0a8"))
ax[0, 0].set(xlabel="Hall flights, ordered by date", ylabel="longest strict run (s)")
q = g.query("mode=='strict' and seconds>=2")
s = ax[0, 1].scatter(q.tas, q.frequency, c=q.seconds, cmap="viridis")
ax[0, 1].plot(rep.tas, rep.frequency, "*", color="#c75324", ms=14)
ax[0, 1].set(xlabel="sensor TAS (m/s)", ylabel="frequency (Hz)")
fig.colorbar(s, ax=ax[0, 1], label="duration (s)")
t = (x.start + x.stop - 2 * rep.start_us) / 2e6
for a, cols, unit in zip(
    ax[1], ["tas groundspeed", "motor left right rudder"], ["m/s", "normalized command"]
):
    for key in cols.split():
        a.plot(t, x[key], ".-", label=key)
    a.legend()
    a.set(xlabel="s from selected onset", ylabel=unit)
fig.suptitle("September train | Hall-cycle averages | star and lower panels: " + rep.flight)
fig.tight_layout()
fig.savefig(o / "train.png", dpi=140)

d = pd.read_csv(o / "beats.csv").set_index("beat")
fields = "y z vx vy vz u v w roll pitch yaw p q r f wl wr dwl dwr rud left right".split()
v = d.loc[4:8, ["d_" + k for k in fields]].T
v["abs_max"] = v.abs().max(axis=1)
v["limit"] = [0.05] * 2 + [0.15] * 6 + [1] * 3 + [0.15] * 3 + [0.01] + [0.1] * 2 + [0.05] * 2 + [0.2] * 3
v["pass"] = v.abs_max <= v.limit
v.to_csv(o / "gates.csv")
assert v["pass"].all()
# Extra diagnostics use state at the end of each applied interval.
p = np.load(r / "fixed/pulse.npz")
z = np.load(r / "fixed/long.npz")
stats = []
for i, case in enumerate(["base", "repeat", "f+", "f-", "s+", "s-", "d+", "d-", "r+", "r-"]):
    for j, axis in enumerate(["frequency", "rudder", "left", "right"]):
        scale = 1 if not j else 180 / np.pi
        y = p["frequency"][:, i] if not j else p["joint"][:, i, j + 1]
        baseline = z["frequency"][: len(y), i] if not j else z["joint"][: len(y), i, j + 1]
        req = p["decoded"][:, i, j] * scale
        e = y[1:] * scale - req
        stats.append(
            dict(
                case=case,
                axis=axis,
                request=req[392],
                actual=y[632] * scale,
                delta=(y[632] - baseline[632]) * scale,
                max_abs_error=np.max(abs(e)),
                rms=np.sqrt(np.mean(e**2)),
                recovered_error=e[-1],
            )
        )
pd.DataFrame(stats).to_csv(o / "tracking.csv", index=False)
