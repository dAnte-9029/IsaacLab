"""One uninterrupted C1A native integration per slot."""
import numpy as np
import torch
from c1a_native import Plant, save
from c1c import CASES, Guidance, setup


def main(a):
    torch.set_num_threads(1)
    batch = setup(a.speed, a.mode)
    sim = Plant(a.output, len(batch))
    e = sim.e
    e.cfg.episode_length_s = 31.
    assert e.max_episode_length-1 == 1859
    assert e._pure_rl_spatial_stage is None and e._pure_rl_longitudinal_stage is None
    sim.init(batch)
    save(a.output/"start.json", dict(cases=CASES[a.mode], rows=batch, mode=a.mode))
    states, inputs, demands = [sim.state()], [], []
    law = Guidance(a.speed, sim.u.numpy())
    for n in range(1800 if a.mode == "base" else 1200):
        u, raw = law.control(states[-8:], a.mode, n)
        demands.append(raw)
        for load, state in sim._interval(torch.as_tensor(u, dtype=sim.u.dtype)):
            states.append(state)
            inputs.append({k:load[k] for k in ("request","target","clipped","flags","limited")})
        if n % 300 == 299:
            print("seconds", (n+1)/60, "position", state["position"], flush=True)
    np.savez(a.output/"run.npz", raw=demands, **{k:np.stack([r[k] for r in rows])
                                                for rows in (states, inputs) for k in rows[0]})
    e.close()
