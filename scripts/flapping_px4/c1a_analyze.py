"""Read only raw native NPZ. Export timestamps, sections, acceptance, matched differences."""
import sys
import pandas as pd
from c1a_math import *

CASES = [
    "base",
    "repeat",
    "roll+",
    "roll-",
    "rollHalf+",
    "rollHalf-",
    "side+",
    "side-",
    "sideHalf+",
    "sideHalf-",
]
NAMES = "x y z vx vy vz roll pitch yaw p q r u v w tas nose track beta vh cx cy cz cvx cvy cvz f wl wr rud left right dwl dwr drud dleft dright governor throttle phase".split()
EVENTS = REF["reasons"]
M = np.array(REF["mass"])
LIM = np.degrees(REF["old"]["tail_limits_rad"][0][1])


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def cols(prefix, arr, keys=NAMES):
    return dict(zip([prefix + k for k in keys], arr))


def state(z, i):
    w = z["velocity"][:, i].astype(float)
    b = z["body_velocity"][:, i].astype(float)
    a = angles(z["quat"][:, i])
    tas = np.linalg.norm(w, axis=1)
    return np.column_stack(
        (
            z["position"][:, i],
            w,
            a,
            z["omega"][:, i],
            b,
            tas,
            -a[:, 1],
            np.degrees(np.unwrap(np.arctan2(w[:, 1], w[:, 0]))),
            np.degrees(np.arcsin(b[:, 1] / tas)),
            np.linalg.norm(w[:, :2], axis=1),
            z["system_com"][:, i],
            z["momentum"][:, i] / M.sum(),
            z["frequency"][:, i],
            np.degrees(z["joint"][:, i]),
            z["joint_velocity"][:, i],
            z["governed"][:, i],
            z["throttle"][:, i],
            z["phase"][:, i],
        )
    )


def score(table, y, goal, stop):
    f = pd.DataFrame(y, columns=NAMES)
    dt = table.t.iloc[-1] - table.t.iloc[-6]
    slope = lambda key: (table["end_" + key].iloc[-1] - table["end_" + key].iloc[-6]) / dt
    s = dict(
        y_peak=f.y.abs().max(),
        height_error=f.z.iloc[-1] - 20,
        tas_rel_rms=rms(table.avg_tas / goal - 1),
        roll_rms=rms(table.avg_roll),
        yaw_rms=rms(table.avg_yaw),
        roll_peak=f.roll.abs().max(),
        last_yaw_rate=slope("yaw"),
        last_climb=slope("z"),
        tas=table.avg_tas.mean(),
        nose=table.avg_nose.mean(),
        beta=table.avg_beta.mean(),
        roll_bias=table.avg_roll.mean(),
        roll_ac_rms=rms(table.avg_roll - table.avg_roll.mean()),
        yaw_change=table.end_yaw.iloc[-1] - f.yaw.iloc[0],
        system_vh=np.hypot(table.avg_cvx, table.avg_cvy).mean(),
        horizontal=table.avg_vh.mean(),
    )
    for key in ["rud", "left", "right"]:
        margin = LIM - f[key].abs()
        s["margin_" + key] = margin.min()
        s["near_" + key] = (margin.iloc[:-1] <= 0.5).mean()
    s["hold"] = stop is None and all(
        abs(s[k]) <= v
        for k, v in zip(
            "y_peak height_error tas_rel_rms roll_rms yaw_rms last_yaw_rate last_climb".split(),
            [1, 1, 0.1, 5, 5, 0.3, 0.1],
        )
    )
    s["safety"] = s["roll_peak"] <= 35 and max(s["near_" + k] for k in ["rud", "left", "right"]) <= 0.05
    s["closure"] = bool(table.closed.iloc[:3].all())
    return s


def impulses(z, i, ident, edges, out):
    pos = z["bpos"][:, i].astype(float)
    vel = z["bvel"][:, i].astype(float)
    spin = z["bomega"][:, i].astype(float)
    cm = np.average(pos, axis=1, weights=M)
    momentum = vel * M[None, :, None]
    rot = xyz(z["bframe"][:, i].reshape(-1, 4)).as_matrix().reshape(len(pos), -1, 3, 3)
    inertia = rot @ np.array(REF["inertia"]).reshape(-1, 3, 3) @ rot.swapaxes(-1, -2)
    hs = (inertia @ spin[..., None])[..., 0].sum(1)
    ho = np.cross(pos - cm[:, None], momentum).sum(1)
    P = momentum.sum(1)
    H = hs + ho
    # Wing forces and free couples at their own COMs. Tail and drag share root COM.
    ids = REF["ids"]
    link = z["link"][:, i, 1:].astype(float)

    def world(q, x):
        return (q @ x[..., None])[..., 0]

    W = rot[:-1, ids[1:]]
    B = rot[:-1, ids[0], None]
    other = z["parts"][:, i, 2:].astype(float)
    F = np.concatenate((world(W, link[:, :, :3]), world(B, other[:, :, :3])), axis=1)
    free = np.concatenate((world(W, link[:, :, 3:]), world(B, other[:, :, 3:])), axis=1)
    arm = pos[:-1, ids[1:] + [ids[0], ids[0]]] - cm[:-1, None]
    torque = free + np.cross(arm, F)
    np.testing.assert_allclose(F.sum(1), z["force_world"][:, i], atol=8e-6)
    G = M.sum() * np.asarray(REF["gravity"])
    # Uniform gravity has zero torque about instantaneous system COM.
    J = np.column_stack((F.sum(1) + G, torque.sum(1))) / 480
    PH = np.c_[P, H]
    step = np.diff(PH, axis=0) - J
    integral = np.vstack((np.zeros(6), J.cumsum(0)))
    parts = np.concatenate((F, torque), axis=2)
    part_sum = np.concatenate((np.zeros((1, 4, 6)), parts.cumsum(0) / 480))
    rows = []
    for k, (l, h) in enumerate([*zip(edges, edges[1:]), (0, len(P) - 1)], 1):
        diff = point(PH, h) - point(PH, l)
        impulse = point(integral, h) - point(integral, l)
        component = point(part_sum, h) - point(part_sum, l)
        keys = "Px Py Pz Hx Hy Hz".split()
        row = dict(
            **ident,
            beat=k if k < len(edges) else "full",
            start=l / 480,
            end=h / 480,
            gravity_z=G[2] * (h - l) / 480,
            **cols("change_", diff, keys),
            **cols("impulse_", impulse, keys),
            **cols("error_", diff - impulse, keys),
            **cols("spin_", point(hs, h) - point(hs, l), "xyz"),
            **cols("orbital_", point(ho, h) - point(ho, l), "xyz"),
        )
        for c, name in zip(component, ["left", "right", "tail", "body"]):
            row.update(cols(name + "_", c, keys))
        rows.append(row)
    pd.DataFrame(
        np.column_stack((np.arange(len(step)) / 480, PH[:-1], PH[1:], J, step)),
        columns=["t"] + [s + c for s in ["start", "end", "impulse", "err"] for c in keys],
    ).to_csv(
        out / ("balance_" + ident["case"] + str(ident["goal"]) + ".csv"), index=False, float_format="%.10g"
    )
    return rows


def main(root):
    out = root / "tables"
    out.mkdir(exist_ok=True)
    beats = []
    scores = []
    checks = []
    injection = []
    balance = []
    trajectory = []
    differences = []
    common = []
    resolution = []
    primaries = {}
    pointloads = []

    def process(z, i, goal, case):
        ident = dict(goal=goal, case=case, slot=i)
        y = state(z, i)
        flags = z["flags"][:, i]
        stop = first(flags)
        valid = len(flags) if stop is None else stop - 1
        phase = z["phase"][:, i].astype(float)
        edges = sections(phase)
        assert len(edges) > 6 and len(y) == 4801
        cmd = z["request"][0, i]
        assert np.all(z["request"][:, i] == cmd) and not z["clipped"][:, i].any()
        info = dict(**ident, **cols("cmd_", cmd, ["Hz", "s_rad", "d_rad", "r_rad"]))
        segment = []
        for j, (l, h) in enumerate(zip(edges, edges[1:]), 1):
            a, b = point(y, l), point(y, h)
            avg = average(y, l, h)
            diff = b - a
            res = np.r_[diff[3:12], diff[1:3], avg[15] - goal]
            mech = np.r_[
                abs(diff[26]) / 0.01, abs(diff[27:29]) / 0.1, abs(diff[29:32]) / 0.2, abs(diff[32:34]) / 0.05
            ]
            idx = np.argmax(abs(res / LIMIT))
            row = dict(
                **info,
                beat=j,
                t=h / 480,
                start=l / 480,
                valid=h <= valid,
                **cols("start_", a),
                **cols("end_", b),
                **cols("avg_", avg),
                **cols("d_", diff),
                max_ratio=max(abs(res / LIMIT)),
                limiting=RES[idx],
                mechanical=max(mech),
                closed=max(abs(res / LIMIT)) <= 1 and max(mech) <= 1 and h <= valid,
                course_deg=np.degrees(np.arctan2(diff[1], diff[0])),
                margin_deg=LIM - max(abs(b[29:32])),
            )
            segment.append(row)
        beats.extend(segment)
        table = pd.DataFrame(segment)
        summary = score(table, y, goal, stop)
        scores.append(
            dict(
                **info,
                **summary,
                first_s=stop / 480 if stop else np.nan,
                reason=",".join(np.array(EVENTS)[flags[stop - 1]]) if stop else "none",
                last_valid=valid / 480,
                **cols("final_", y[-1]),
                **cols("peak_abs_", abs(y).max(0)),
                **cols("valid_end_", y[valid]),
            )
        )
        for k in range(0, len(y), 8):
            trajectory.append(dict(**ident, t=k / 480, valid=k <= valid, **cols("", y[k])))
        if case in ["solo", "C0"]:
            primaries[(goal, case)] = y
            balance.extend(impulses(z, i, ident, edges, out))
            pointloads.append(
                pd.DataFrame(
                    np.c_[np.arange(len(y) - 1) / 480, z["parts"][:, i].reshape(-1, 24)],
                    columns=["t"]
                    + [
                        part + "_" + k
                        for part in ["L", "R", "tail", "body"]
                        for k in "Fx Fy Fz Mx My Mz".split()
                    ],
                ).assign(case=case, goal=goal)
            )
            for phase_frac in [0, 0.25, 0.5, 0.75]:
                # Change the section on the same free trajectory, never write interpolants.
                start = np.searchsorted(phase, phase[0] + 2 * np.pi * phase_frac)
                z1 = {
                    k: v[start:]
                    for k, v in z.items()
                    if k in ["phase", "position", "velocity", "omega", "quat"]
                }
                linear = residuals(z1, i, goal, 3)
                alt = residuals(z1, i, goal, 3, True)
                for j, (u, w) in enumerate(zip(linear, alt), 1):
                    checks.append(
                        dict(
                            **ident,
                            origin_phase=phase[start],
                            step=start,
                            beat=j,
                            peak=max(abs(u / LIMIT)),
                            interp_peak=max(abs((u - w) / LIMIT)),
                            **cols("linear_", u, RES),
                            **cols("cubic_", w, RES),
                        )
                    )
        return y, table, valid

    for goal, tag in [(9.25, "925"), (8.7, "870")]:

        def load(path):
            with np.load(path) as z:
                return dict(z)

        solo = load(root / "solo" / f"run_{goal}.npz")
        single, st, _ = process(solo, 0, goal, "solo")
        runs = {}
        for typ in ["baseline", "trial"]:
            z = load(root / (typ + tag) / f"run_{goal}.npz")
            runs[typ] = [process(z, i, goal, CASES[i] if typ == "trial" else f"zero{i}") for i in range(10)]
        baseline = runs["baseline"]
        trial = runs["trial"]
        for i, (c, b) in enumerate(zip(trial, baseline)):
            dy = c[0][0] - b[0][0]
            rot = Rotation.from_euler("xyz", b[0][0, 6:9], degrees=True)
            db = rot.inv().apply(dy[3:6])
            injection.append(
                dict(
                    goal=goal,
                    case=CASES[i],
                    slot=i,
                    **cols("delta_", dy),
                    **cols("body_injection_", db, "xyz"),
                    wing_sync=max(abs(c[0][:, 27] + c[0][:, 28])),
                    wing_rate_sync=max(abs(c[0][:, 32] + c[0][:, 33])),
                    history_peak=abs(z["history"][:, i] - z["history"][0, i]).max(),
                    phase_cmd_error=abs(z["twist"][:, i] - z["analytic"][:, i]).max(),
                )
            )
            for name, ref in [("solo", single), ("slot0", baseline[0][0])]:
                resolution.append(
                    dict(
                        goal=goal,
                        slot=i,
                        reference=name,
                        **cols("max_", abs(b[0] - ref).max(0)),
                        **cols(
                            "three_",
                            abs(b[0][: int(st.t.iloc[2] * 480) + 2] - ref[: int(st.t.iloc[2] * 480) + 2]).max(
                                0
                            ),
                        ),
                    )
                )
        for j, label in enumerate(["roll", "rollHalf", "side", "sideHalf"]):
            hi = 2 + 2 * j
            lo = hi + 1
            a, b = trial[hi], trial[lo]
            amp = (
                (a[0][0, 6] - b[0][0, 6]) / 2
                if j < 2
                else (injection[hi - 10]["body_injection_y"] - injection[lo - 10]["body_injection_y"]) / 2
            )
            until = min(a[2], b[2], baseline[hi][2], baseline[lo][2]) / 480
            keys = "avg_roll avg_v avg_p avg_q avg_r d_yaw avg_yaw avg_nose avg_tas d_z end_y avg_beta avg_vz".split()
            for ix, row in a[1].iterrows():
                if row.t > until:
                    break

                def get(item):
                    return item[1].loc[ix, keys].to_numpy(float)

                u = get(a) - get(baseline[hi])
                v = get(b) - get(baseline[lo])
                odd = (u - v) / 2
                even = (u + v) / 2
                noise = np.ptp([get(item) for item in baseline], axis=0)
                differences.append(
                    dict(
                        goal=goal,
                        channel=label,
                        amp=amp,
                        beat=ix + 1,
                        t=row.t,
                        until=until,
                        **cols("plus_", u, keys),
                        **cols("minus_", v, keys),
                        **cols("odd_", odd, keys),
                        **cols("even_", even, keys),
                        **cols("slope_", odd / amp, keys),
                        **cols("noise_", noise, keys),
                        **cols("ref_", get(baseline[hi]), keys),
                    )
                )
    c0 = load(root / "solo/c0long.npz")
    process(c0, 0, 9.25, "C0")
    for name, rows in [
        ("cycles", beats),
        ("scores", scores),
        ("injection", injection),
        ("balance", balance),
        ("phase_check", checks),
        ("paired", differences),
        ("resolution", resolution),
        ("trajectory60", trajectory),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, float_format="%.11g")
    pd.concat(pointloads).to_csv(out / "loads480.csv", index=False, float_format="%.9g")
    q = pd.DataFrame(scores)
    duration = q[q.case.isin(["C0", "solo"])].last_valid.min()
    for r in scores:
        if r["case"] not in ["C0", "solo"]:
            continue
        y = primaries[r["goal"], r["case"]][: round(duration * 480) + 1]
        common.append(
            dict(
                goal=r["goal"],
                case=r["case"],
                duration=duration,
                y_peak=abs(y[:, 1]).max(),
                **cols("end_", y[-1]),
            )
        )
    pd.DataFrame(common).to_csv(out / "common.csv", index=False)
    print(
        q[q.case.isin(["C0", "solo", "base", "repeat"])][
            "goal case first_s closure hold safety y_peak height_error tas nose last_yaw_rate last_climb roll_rms yaw_rms beta".split()
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
