"""B.3 batches use the C1A native interval without resets."""
import numpy as np
import torch
from c1a_native import Plant, save
from c1b2 import Cascade
from c1b3 import initial, targets, ROLL


def main(a):
    torch.set_num_threads(1)
    cases, batch, shift = initial(a.speed, a.mode)
    sim = Plant(a.output, len(batch))
    e = sim.e
    e.cfg.episode_length_s = 31.
    assert e.max_episode_length-1 == 1859
    assert e._pure_rl_spatial_stage is None and e._pure_rl_longitudinal_stage is None
    sim.init(batch)
    ids = torch.tensor(np.flatnonzero(shift.any(axis=1)))
    if len(ids):
        root = e._spawn_root_state.clone()
        root[:, 1:3] += torch.tensor(shift)
        root[:, 3:] = torch.cat((e._robot.data.root_quat_w, e._robot.data.root_lin_vel_w,
                                 e._robot.data.root_ang_vel_w), 1)
        e._robot.write_root_state_to_sim(root[ids], env_ids=ids)
        e.scene.write_data_to_sim()
        e.scene.update(dt=sim.dt)
    save(a.output/"start.json", dict(cases=cases, rows=batch, shift=shift, mode=a.mode))
    states, inputs = [sim.state()], []
    if a.mode == "joint":
        from c1b3 import Joint
        law = Joint(a.speed, sim.u.numpy())
    else:
        law = Cascade("line", a.speed, batch[0,9], ROLL[a.speed])
    for n in range(360 if a.mode == "probe" else 1800):
        u = sim.u.clone()
        if a.mode == "joint":
            u = torch.as_tensor(law.step(states[-8:], targets(a.speed, cases, n)), dtype=u.dtype)
        else:
            u[:, 2] += torch.as_tensor(law.step(states[-1])[0])
            if a.mode == "probe" and 60 <= n < 90:
                u[:, 0] += torch.tensor([.12, -.12, 0., 0.])
                u[:, 1] += torch.deg2rad(torch.tensor([0., 0., .6, -.6]))
        for load, state in sim._interval(u):
            states.append(state)
            inputs.append({k:load[k] for k in ("request","target","clipped","flags","limited")})
        pos = e._robot.data.root_pos_w - e.scene.env_origins
        assert torch.equal(e._straight_line_cross_track_m(pos), pos[:, 1])
        if n % 300 == 299:
            print("seconds", (n+1)/60, "height", state["position"][:, 2], flush=True)
    np.savez(a.output/"run.npz", **{k:np.stack([r[k] for r in rows])
                                    for rows in (states, inputs) for k in rows[0]})
    e.close()
