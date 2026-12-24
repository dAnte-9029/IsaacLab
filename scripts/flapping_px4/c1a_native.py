"""C1A. Only initialize at restarts. All trajectories advance by C0 Native._interval."""
import time
import torch
from c0_native import Native, arrays, codec
from c1a_math import *


def save(path, m):
    path.write_text(json.dumps(m, indent=2, default=lambda x: x.tolist()))


MEM = "_actions _act_cmd _act_lpf _phase _freq _phase_throttle _phase_target_frequency_hz _requested_frequency_hz _applied_frequency_hz _frequency_slew_hz_per_s _frequency_governor_limited _phase_acceleration_rad_s2 _rudder_cmd _left_elevon_cmd _right_elevon_cmd _roll_cmd _elevator_cmd _elevon_pitch_cmd _elevon_roll_cmd _joint_targets episode_length_buf".split()


class Plant(Native):
    def __init__(self, out, n):
        super().__init__(out, reference=REF, num_envs=n)
        info = json.loads((out / "plant.json").read_text())
        for k in ["mass", "com", "inertia", "tail", "drive", "geometry", "gravity", "actuators"]:
            assert info[k] == REF[k], k
        assert info["config"]["control_aero_3d"] == REF["config"]["control_aero_3d"] and info["active"] == n
        self.full = False
        self.fast = False

    def init(self, x):
        e = self.e
        x = np.broadcast_to(x, (self.n, 13)).copy()
        u = command(x)
        self.age.zero_()
        e._sim_step_counter = e.common_step_counter = 0
        for j, (f, s, d, r) in enumerate(x[:, 9:]):
            self.x = [x[j, 0], -x[j, 4], f, s, r, d]
            (
                e.cfg.reset_forward_speed_mps,
                e.cfg.reset_pitch_deg,
                e.cfg.reset_flap_hz,
                e.cfg.reset_elevon_pitch_deg,
                e.cfg.reset_rudder_deg,
                e.cfg.reset_elevon_roll_deg,
            ) = self.x
            e._reset_idx(torch.tensor([j]))
        self.x = REF["best"]
        rot = Rotation.from_euler("xyz", x[:, 3:6], degrees=True)
        root = e._spawn_root_state.clone()
        root[:, 3:] = torch.tensor(
            np.c_[np.roll(rot.as_quat(), 1, axis=1), x[:, :3], rot.apply(x[:, 6:9])], dtype=root.dtype
        )
        e._robot.write_root_state_to_sim(root)
        assert not e._straight_line_heading_rad.any()
        e._joint_targets.copy_(e._robot.data.joint_pos[:, e._joint_ids])
        e._robot.set_joint_position_target(e._joint_targets[:, 2:], joint_ids=e._joint_ids[2:])
        e.scene.write_data_to_sim()
        e.scene.update(dt=self.dt)
        self.u = torch.tensor(u, dtype=torch.float32)
        assert torch.allclose(codec(self.u, self.freq, self.tail)[0], e._actions, atol=3e-7)

    def snapshot(self, path):
        e = self.e
        d = e._robot.data
        assert e._sim_step_counter % 8 == 0
        np.savez(
            path,
            **arrays(**{k: getattr(e, k) for k in MEM}),
            age=self.age.numpy(),
            u=self.u.numpy(),
            root=torch.cat((d.root_pos_w, d.root_quat_w, d.root_lin_vel_w, d.root_ang_vel_w), 1).numpy(),
            joint=d.joint_pos.numpy(),
            jv=d.joint_vel.numpy(),
            native_q=(e._q_cmd + e._wing_mid_L).numpy(),
            native_qd=e._qd_cmd.numpy(),
            steps=e._sim_step_counter,
            common=e.common_step_counter
        )

    def restore(self, path):
        e = self.e
        with np.load(path) as z:
            self.reset()
            e._robot.write_root_state_to_sim(torch.tensor(z["root"]))
            e._robot.write_joint_state_to_sim(torch.tensor(z["joint"]), torch.tensor(z["jv"]))
            for k in MEM:
                getattr(e, k).copy_(torch.tensor(z[k]))
            self.u = torch.tensor(z["u"])
            self.age.copy_(torch.tensor(z["age"]))
            e._sim_step_counter = int(z["steps"])
            e.common_step_counter = int(z["common"])
            e._ideal_inverse_phase_state.phase_rad.copy_(e._phase)
            e._ideal_inverse_phase_state.frequency_hz.copy_(e._freq)
            e._native_holonomic.set_targets(
                e._native_holonomic_joint_paths, z["native_q"].tolist(), z["native_qd"].tolist()
            )
            e._robot.set_joint_position_target(e._joint_targets[:, 2:], joint_ids=e._joint_ids[2:])
            e.scene.write_data_to_sim()
            e.scene.update(dt=self.dt)

    def state(self):
        e = self.e
        d = e._robot.data
        if self.fast:
            return arrays(
                position=d.root_pos_w - e.scene.env_origins,
                velocity=d.root_lin_vel_w,
                quat=d.root_quat_w,
                omega=d.root_ang_vel_b,
                phase=e._phase,
                joint=d.joint_pos[:, e._joint_ids],
                joint_velocity=d.joint_vel[:, e._joint_ids],
            )
        z = super().state()
        z.update(
            arrays(
                governed=e._applied_frequency_hz,
                throttle=e._phase_throttle,
                accel=e._phase_acceleration_rad_s2,
            )
        )
        if self.full:
            z.update(
                arrays(
                    bpos=d.body_com_pos_w,
                    bvel=d.body_com_lin_vel_w,
                    bomega=d.body_com_ang_vel_w,
                    bquat=d.body_com_quat_w,
                    bframe=d.body_link_quat_w,
                )
            )
        return z

    def loads(self, *args):
        if self.fast:
            return {}
        return super().loads(*args)

    def advance(self, count, path=None):
        t = time.monotonic()
        rows = [self.state()]
        loads = []
        for _ in range(count):
            for load, state in self._interval(self.u):
                rows.append(state)
                loads.append(load)
        z = {k: np.stack([row[k] for row in data]) for data in (rows, loads) for k in data[0]}
        if path:
            np.savez(self.out / path, **z)
            print(path, count, time.monotonic() - t, flush=True)
        assert not z["flags"][:, :, 5:].any()
        return z


def pre(sim):
    out = sim.out
    sim.u = sim.base
    sim.reset()
    z = sim.advance(129, "c0")
    v = values(z, 0)
    # Only use the root values as a numerical seed. Rebuild the mechanism at phase zero.
    seed = X0.copy()
    seed[:9] = point(v, sections(z["phase"][:, 0])[3])[:9]
    save(out / "seed.json", dict(x=seed, command=command(seed)))
    sim.init(seed)
    sim.advance(16)
    sim.snapshot(out / "restart.npz")
    a = sim.advance(48, "continue")
    sim.restore(out / "restart.npz")
    b = sim.advance(48, "restarted")
    fields = [
        "position",
        "velocity",
        "omega",
        "quat",
        "joint",
        "joint_velocity",
        "history",
        "phase",
        "frequency",
        "episode",
        "governed",
        "total",
    ]
    err = lambda x, y: {k: np.max(abs(x[k] - y[k])) for k in fields}
    diagnostics = dict(restart=err(a, b))
    sim.init(X0)
    sim.u[2, 1] += 0.03
    sim.advance(2)
    sim.reset([2])
    sim.u[2] = sim.base[2]
    a = sim.advance(1)
    sim.init(X0)
    sim.u[2, 1] += 0.03
    sim.advance(2)
    sim.u[2] = sim.base[2]
    b = sim.advance(1)
    other = [i for i in range(sim.n) if i != 2]
    diagnostics["neighbor"] = {k: np.max(abs(a[k][:, other] - b[k][:, other])) for k in fields}
    diagnostics["local"] = {k: np.max(abs(a[k][:, 2] - z[k][: len(a[k]), 2])) for k in fields}
    save(out / "pre.json", diagnostics)
    print(diagnostics, flush=True)
    assert max(diagnostics["neighbor"].values()) < 1e-5
    assert max(diagnostics["restart"].values()) < 0.01
    import pandas as pd

    ref = pd.read_csv(C0 / "beats.csv")
    endpoints = np.array([point(v, t) for t in sections(z["phase"][:, 0])[1:]])
    assert np.max(abs(endpoints[:, 10] - ref.end_z.values[:8])) < 0.0002


def main(a):
    torch.set_num_threads(1)
    save(a.output / "protocol.json", PROTOCOL)
    sim = Plant(a.output, dict(pre=17, solve=29, trial=10, baseline=10, solo=1)[a.mode])
    if a.mode == "pre":
        pre(sim)
    elif a.mode == "solve":
        from c1a_solve import solve

        solve(sim, a.solutions)
    else:
        from c1a_solve import trial

        trial(sim, a)
    sim.e.close()
