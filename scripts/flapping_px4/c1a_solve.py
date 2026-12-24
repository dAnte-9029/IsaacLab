from c1a_math import *
from c1a_native import save
import pandas as pd


def solve(sim, pre):
    assert (pre / "DONE").is_file()
    x = np.array(json.loads((pre / "seed.json").read_text())["x"])
    sim.fast = True
    rows = []
    spectrum = []
    for goal in [9.25, 8.7]:
        if goal == 8.7:
            x[0] -= 0.55
        best = np.inf
        num = 1
        for it in range(12):
            h = FD * (1 if it < 3 else 0.7)
            batch = np.vstack([x, x + np.diag(h), x - np.diag(h), x, x])
            sim.init(batch)
            z = sim.advance(int(np.ceil((num + 0.02) * 60 / batch[:, 9].min())), f"fit_{goal}_{it:02}")
            assert not z["flags"].any()
            residual = np.array([residuals(z, i, goal, num) for i in range(len(batch))])
            for i, c in enumerate(batch):
                for j, v in enumerate(residual[i]):
                    rows.append(
                        dict(
                            goal=goal,
                            it=it,
                            slot=i,
                            beat=j + 1,
                            **dict(zip(KEYS, c)),
                            **dict(zip(["err_" + s for s in RES], v)),
                            max_ratio=max(abs(v / LIMIT)),
                        )
                    )
            y = (residual / LIMIT).reshape(len(batch), -1)
            jac = ((y[1:14] - y[14:27]) * SCALE[:, None] / (2 * h[:, None])).T
            sv = np.linalg.svd(jac[:12], compute_uv=False)
            spectrum.append(
                dict(
                    goal=goal,
                    it=it,
                    rank=int(sum(sv > sv[0] * 1e-4)),
                    noise=max(abs(y[-1] - y[0])),
                    **{f"sv{i}": v for i, v in enumerate(sv)},
                )
            )
            pd.DataFrame(rows).to_csv(sim.out / "candidates.csv", index=False)
            pd.DataFrame(spectrum).to_csv(sim.out / "rank.csv", index=False)
            peak = np.max(abs(y[0]))
            print(
                goal,
                it,
                num,
                round(peak, 4),
                np.round(x, 5),
                np.round(residual[0, 0] / LIMIT, 3),
                sv[-1],
                flush=True,
            )
            if num == 3 and peak < best:
                best = peak
                solution = x.copy()
                save(
                    sim.out / f"{goal}.json",
                    dict(
                        x=x,
                        command=command(x),
                        phase=0,
                        position=[0, 0, 20],
                        order=KEYS,
                        goal=goal,
                        it=it,
                        ratio=peak,
                        mechanism="native analytic phase 0 using constant command",
                    ),
                )
            if num == 3 and peak < 0.075:
                break
            if peak < 0.5 or it >= 5:
                num = 3
            # Select the near-level member of the one-parameter family.
            prior = np.zeros((2, 13))
            prior[0, 3] = SCALE[3] * 0.5
            prior[1, 5] = SCALE[5] * 0.08
            delta = np.linalg.lstsq(
                np.vstack([jac, prior, 0.018 * np.eye(13)]),
                -np.r_[y[0], x[3] * 0.5, x[5] * 0.08, np.zeros(13)],
                rcond=1e-7,
            )[0]
            x = np.clip(x + SCALE * delta / max(1, np.max(abs(delta)) / 2.5), LO + FD, HI - FD)
        x = solution.copy()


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


def trial(sim, a):
    sim.full = True
    for goal in [a.speed] if a.mode != "solo" else [9.25, 8.7]:
        spec = json.loads((a.solutions / f"{goal}.json").read_text())
        x = np.array(spec["x"])
        np.testing.assert_allclose(command(x), spec["command"], atol=1e-12)
        batch = np.tile(x, (sim.n, 1))
        if a.mode == "trial":
            for i, k in enumerate([1, -1, 0.5, -0.5]):
                batch[2 + i] = perturb(x, roll=0.5 * k)
                batch[6 + i] = perturb(x, side=0.1 * k)
        save(
            sim.out / f"start_{goal}.json",
            dict(rows=batch, commands=command(batch), cases=CASES[: sim.n], goal=goal),
        )
        sim.init(batch)
        z = sim.advance(600, f"run_{goal}")
        print(goal, residuals(z, 0, goal, 3) / LIMIT, flush=True)
    if a.mode == "solo":
        sim.reset()
        sim.u = sim.base
        sim.advance(600, "c0long")
