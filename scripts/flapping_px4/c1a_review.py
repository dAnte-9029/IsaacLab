"""Derived diagnostics and plots. No raw flight files."""
import sys
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from c1a_math import *


def restart_and_momentum(root, out):
    """Export measured t=0 channels and COM-frame contributions at every phase section."""
    rows = []
    for goal in [9.25, 8.7]:
        spec = json.loads((root / "opt" / f"{goal}.json").read_text())
        with np.load(root / "solo" / f"run_{goal}.npz") as a:
            y = {
                k: a[k][0, 0].tolist()
                for k in (
                    "position",
                    "velocity",
                    "quat",
                    "omega",
                    "joint",
                    "joint_velocity",
                    "history",
                    "phase",
                    "frequency",
                    "governed",
                    "throttle",
                    "accel",
                    "target",
                    "episode",
                )
            }
            y["omega_world"] = a["bomega"][0, 0, 0].tolist()
            y["velocity_reference"] = "root COM world"
            y["position_reference"] = "link origin relative to scene"
            y["joint_order"] = REF["old"]["joint_names"]
            y["wxyz"] = True
            spec["measured_start"] = y
            (out / f"{goal}.json").write_text(json.dumps(spec, indent=2))
            m = np.array(REF["mass"])
            rr = a["bpos"][:, 0].astype(float)
            center = np.average(rr, axis=1, weights=m)
            vel = a["bvel"][:, 0].astype(float)
            omega = a["bomega"][:, 0].astype(float)
            rot = xyz(a["bframe"][:, 0].reshape(-1, 4)).as_matrix().reshape(len(rr), -1, 3, 3)
            inert = rot @ np.array(REF["inertia"]).reshape(-1, 3, 3) @ rot.swapaxes(-1, -2)
            P = vel * m[None, :, None]
            spin = (inert @ omega[..., None])[..., 0]
            orbital = np.cross(rr - center[:, None], P)
            for k, t in enumerate(sections(a["phase"][:, 0])):
                for j, body in enumerate(REF["body"]):
                    row = dict(goal=goal, beat=k, t=t / 480, body=body)
                    for label, v in [("P", P), ("spin", spin), ("orbital", orbital)]:
                        row.update({label + c: val for c, val in zip("xyz", point(v, t)[j])})
                    rows.append(row)
    pd.DataFrame(rows).to_csv(out / "body_momentum.csv", index=False)


def main(root):
    out = root / "tables"

    def read(name):
        return pd.read_csv(out / (name + ".csv"))

    restart_and_momentum(root, out)
    c = read("cycles")
    s = read("scores")
    p = read("paired")
    tr = read("trajectory60")
    nominal = tr[tr.case.isin(["solo", "C0"])]
    nominal.to_csv(out / "nominal60.csv", index=False)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "font.size": 10,
        }
    )

    def finish(fig, title, name):
        fig.suptitle(title, fontsize=15)
        fig.tight_layout()
        fig.savefig(out / (name + ".png"), dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(11, 8))
    colours = ["#8c4627", "#006e79", "#6346a0"]
    groups = [(9.25, "C0"), (9.25, "solo"), (8.7, "solo")]
    for (goal, key), color in zip(groups, colours):
        g = nominal[(nominal.case == key) & (nominal.goal == goal)]
        b = c[(c.case == key) & (c.goal == goal)]
        for ax, x, u in zip(
            axes.flat,
            ["y", "z", "avg_tas", "avg_yaw", "avg_roll", "avg_nose"],
            ["cross-track (m)", "height (m)", "mean TAS (m/s)", "yaw (deg)", "roll (deg)", "nose up (deg)"],
        ):
            f = b if x.startswith("avg") else g
            ax.plot(f.t, f[x], color=color, label="C0" if key == "C0" else f"{goal} m/s")
            ax.set_ylabel(u)
            if key == "C0":
                ax.axvline(9.15, color=color, ls=":", lw=1)
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel("elapsed seconds")
    finish(fig, "Open loop | cycle means and root position | dotted: C0 task exit", "holding")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    for i, goal in enumerate([9.25, 8.7]):
        g = c[(c.case == "solo") & (c.goal == goal)]
        for label, column, limit in [
            ("lateral", "d_y", 0.003),
            ("vertical", "d_z", 0.003),
            ("yaw", "d_yaw", 0.03),
            ("vertical speed", "d_vz", 0.01),
        ]:
            axes[0, i].plot(g.beat, g[column].abs() / limit, label=label)
        axes[0, i].axhline(1, color="k", ls="--", lw=0.8)
        axes[0, i].axvspan(1, 3, alpha=0.12)
        axes[0, i].set_title(f"{goal} m/s")
        axes[0, i].set_ylabel("fraction of tolerance")
        axes[1, i].plot(g.beat, g.end_y * 100, label="lateral")
        axes[1, i].plot(g.beat, (g.end_z - 20) * 100, label="height error")
        axes[1, i].set(xlabel="cycle", ylabel="section displacement (cm)")
    for ax in axes[:, 0]:
        ax.legend(fontsize=8)
    finish(fig, "Phase closure | fixed first three cycles shaded", "closure")
    rows = []
    stage = []
    for label in ["roll", "side"]:
        fig, axes = plt.subplots(3, 2, figsize=(11, 8))
        for i, goal in enumerate([9.25, 8.7]):
            g = p[(p.goal == goal) & (p.channel == label)]
            h = p[(p.goal == goal) & (p.channel == label + "Half")].iloc[: len(g)]
            assert np.allclose(g.t, h.t)
            for ax, name, unit in zip(
                axes[:, i],
                ["avg_roll", "avg_r", "d_yaw"],
                ["roll (deg)", "r (rad/s)", "yaw change (deg/cycle)"],
            ):
                ax.plot(g.t, g["odd_" + name], color=colours[1], lw=2.4, label="full odd")
                ax.plot(
                    h.t,
                    h["odd_" + name].values * g.amp.values / h.amp.values,
                    color="#d36b1a",
                    ls="--",
                    label="rescaled half odd",
                )
                ax.plot(g.t, g["even_" + name], color=colours[2], label="even")
                ax.set_ylabel(unit)
            axes[0, i].set_title(f"{goal} m/s")
            axes[-1, i].set_xlabel("common valid seconds")
            for name in "avg_roll avg_v avg_p avg_r d_yaw avg_q avg_nose avg_tas avg_vz".split():
                col = "slope_" + name
                rows.append(
                    dict(
                        goal=goal,
                        channel=label,
                        field=name,
                        beats=len(g),
                        until=g.t.iloc[-1],
                        relative_L2=np.linalg.norm(g[col].values - h[col].values) / np.linalg.norm(g[col]),
                        odd_peak=g["odd_" + name].abs().max(),
                        even_peak=g["even_" + name].abs().max(),
                        noise_peak=g["noise_" + name].max(),
                    )
                )
            for n, ix in zip(["early", "middle", "late"], np.array_split(np.arange(len(g)), 3)):
                u = g.iloc[ix]
                stage.append(
                    dict(
                        goal=goal,
                        channel=label,
                        stage=n,
                        first=int(u.beat.iloc[0]),
                        last=int(u.beat.iloc[-1]),
                        **{
                            k: np.sqrt(np.mean(u[k] ** 2))
                            for k in u
                            if k.startswith(("odd_", "even_", "noise_", "ref_"))
                        },
                    )
                )
        axes[0, 0].legend(fontsize=8)
        finish(
            fig,
            ("Roll +/-0.5 deg" if label == "roll" else "Lateral velocity +/-0.10 m/s")
            + " | matched baseline removed",
            label,
        )
    pd.DataFrame(rows).to_csv(out / "half_check.csv", index=False)
    pd.DataFrame(stage).to_csv(out / "stages.csv", index=False)
    bal = read("balance")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    for i, goal in enumerate([9.25, 8.7]):
        g = bal[(bal.goal == goal) & (bal.case == "solo") & (bal.beat != "full")]
        for ax, typ, unit in zip(axes[:, i], ["P", "H"], ["linear (N s)", "angular (N m s)"]):
            for j, k in enumerate("xyz"):
                ax.plot(g.end, g["error_" + typ + k], color=colours[j], label=k)
            ax.set_ylabel(unit)
        axes[0, i].set_title(str(goal) + " m/s")
        axes[1, i].set_xlabel("elapsed seconds")
    axes[0, 0].legend()
    finish(fig, "Momentum change minus external impulse per full cycle", "balance")
    if (root / "obs/obs.csv").exists():
        obs = pd.read_csv(root / "obs/obs.csv")
        g = obs[(obs.source == "native") & (obs.time == "pub")]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for i, (k, label) in enumerate(
            zip(
                ["dh", "integral", "deriv_integral"],
                ["height change", "integral of -vz", "integral of -z_deriv"],
            )
        ):
            axes[0].bar(np.arange(4) + (i - 1) * 0.22, g[k], width=0.22, color=colours[i], label=label)
        axes[0].set_xticks(np.arange(4), ["Sep 28", "Sep 12", "Sep 13 A", "Sep 13 B"])
        axes[0].set_ylabel("m")
        axes[0].legend(fontsize=8)
        axes[1].scatter(g.tas, g.nose, c=colours[0], label="train segments")
        q = s[s.case == "solo"]
        axes[1].scatter(q.tas, q.nose, c=colours[1], marker="*", s=130, label="simulation")
        axes[1].set(xlabel="TAS (m/s)", ylabel="mean nose up (deg)")
        axes[1].legend()
        finish(fig, "Observation check | separate measurement channels", "observations")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
