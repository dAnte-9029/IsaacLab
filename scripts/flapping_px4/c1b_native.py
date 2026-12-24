"""C1B.1 closed loop and signed pulses on the unchanged C1A plant."""
import json
import numpy as np
import torch
from c1a_math import ROOT, command, perturb
from c1a_native import Plant, save
from c1a_solve import CASES


def main(a):
    torch.set_num_threads(1)
    probe = a.mode == "probe"
    sim = Plant(a.output, 10)
    spec = json.loads((ROOT / f"docs/audits/2026-12-22-c1a/{a.speed}.json").read_text())
    x = np.array(spec["x"])
    np.testing.assert_allclose(command(x), spec["command"], atol=1e-12)
    batch = np.tile(x, (10, 1))
    if not probe:
        from c1b_control import Feedback
        control = Feedback(a.mode, x[9], np.deg2rad(x[3]))
        for i, k in enumerate([1, -1, 0.5, -0.5]):
            batch[2 + i] = perturb(x, roll=0.5*k)
            batch[6 + i] = perturb(x, side=0.1*k)
    save(a.output / "start.json", dict(rows=batch, mode=a.mode, cases=None if probe else CASES))
    sim.init(batch)
    states = [sim.state()]
    inputs = []
    for n in range(180 if probe else 600):
        u = sim.u.clone()
        if probe:
            for i, start in [(2, 0), (6, 8)]:
                if start <= n < start + 17:
                    u[i:i+2, 2] += torch.deg2rad(torch.tensor([1., -1.]))
                    u[i+2:i+4, 3] += torch.deg2rad(torch.tensor([1., -1.]))
        else:
            z = states[-1]
            u[:, 2:] += torch.as_tensor(control(z["euler"], z["omega"]))
        for load, state in sim._interval(u):
            states.append(state)
            inputs.append({k:load[k] for k in ("request","target","clipped","flags")})
    np.savez(a.output / "run.npz", **{k:np.stack([r[k] for r in rows]) for rows in (states, inputs) for k in rows[0]})
    sim.e.close()
