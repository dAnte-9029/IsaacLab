"""Continuous C1B.2 runs. Only extend the administrative horizon."""
import numpy as np
import torch
from c1a_native import Plant, save
from c1b2 import CASES, Cascade, initial, reference


def main(a):
    torch.set_num_threads(1)
    batch, offset = initial(a.speed)
    f = batch[0, 9]
    ref = reference(a.archive, a.speed, f)
    law = Cascade(a.mode, a.speed, f, ref)
    sim = Plant(a.output, len(batch))
    e = sim.e
    old = e.max_episode_length - 1
    e.cfg.episode_length_s = 31.
    assert e.max_episode_length - 1 > 1800
    save(a.output / "start.json", dict(rows=batch, offset=offset, cases=CASES, mode=a.mode,
                                       ref_rad=ref, old_timeout=old, timeout=e.max_episode_length-1))
    sim.init(batch)
    root = e._spawn_root_state.clone()
    root[:, 1] += torch.tensor(offset)
    root[:, 3:] = torch.cat((e._robot.data.root_quat_w, e._robot.data.root_lin_vel_w,
                             e._robot.data.root_ang_vel_w), 1)
    e._robot.write_root_state_to_sim(root[7:], env_ids=torch.arange(7, len(batch)))
    e.scene.write_data_to_sim()
    e.scene.update(dt=sim.dt)
    states = [sim.state()]
    inputs, banks = [], []
    assert e._pure_rl_spatial_stage is None and e._pure_rl_longitudinal_stage is None
    for n in range(1800):
        u = sim.u.clone()
        delta, bank = law.step(states[-1])
        banks.append(bank)
        u[:, 2] += torch.as_tensor(delta)
        for load, state in sim._interval(u):
            states.append(state)
            inputs.append({k: load[k] for k in ("request", "target", "clipped", "flags")})
        pos = e._robot.data.root_pos_w - e.scene.env_origins
        assert torch.equal(e._straight_line_cross_track_m(pos), pos[:, 1])
        if n % 300 == 299:
            print("seconds", (n+1)/60, "y", state["position"][:, 1], flush=True)
    np.savez(a.output / "run.npz", bank=banks,
             **{k: np.stack([r[k] for r in rows]) for rows in (states, inputs) for k in rows[0]})
    sim.e.close()
