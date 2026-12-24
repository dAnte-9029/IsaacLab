"""C0 CPU PhysX. Import after AppLauncher. SI, wxyz, world Z up, body FLU."""
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from flapping_bot.physics.control_aero_3d import added_mass_wrench, ULLTConfig

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "logs/control_aero_3d/periodic_trim_lateral_v1/I3D_refined"
CASES = ["base", "repeat", "f+", "f-", "s+", "s-", "d+", "d-", "r+", "r-"]
REASONS = ["ground", "tilt", "cross_track", "height", "timeout", "contact", "nonfinite"]


def frozen():
    x = json.loads((OLD / "search.json").read_text())["best"]
    assert x == json.loads((OLD / "sustain.json").read_text())["best"]
    np.testing.assert_array_equal(x, np.load(OLD / "sustain_best.npz")["xs"][0])
    return x


def mix(u):
    f, s, d, r = u.unbind(-1)
    return torch.stack((f, r, s + d, s - d), -1)


def codec(u, freq, tail, ac=None):
    if ac is None:
        from flapping_bot.direct.flapping_bot import action_contract as ac
    raw = mix(u)
    a = ac.frequency_hz_to_normalized_action(raw[:, 0], **freq)
    b = ac.joint_position_to_normalized_action(raw[:, 1:], **tail)
    decoded = torch.cat(
        (
            ac.normalized_action_to_frequency_hz(a, **freq)[:, None],
            ac.normalized_action_to_joint_position(b, **tail),
        ),
        1,
    )
    return torch.cat((a[:, None], b), 1), decoded


def transform(rot, arm, force, moment):
    f = (rot @ force.unsqueeze(-1)).squeeze(-1)
    m = (rot @ moment.unsqueeze(-1)).squeeze(-1) + torch.linalg.cross(arm, f)
    return torch.cat((f, m), -1)


def arrays(**kw):
    return {k: v.detach().numpy().copy() for k, v in kw.items()}


class Native:
    def __init__(self, out, *, reference=None, num_envs=17):
        from flapping_bot.direct.flapping_bot.straight_flight_env import (
            FlappingBotStraightFlightEnv,
            FlappingBotStraightFlightDeLaurierMeasuredPureRLEnvCfg,
        )
        from flapping_bot.physics.control_aero_3d import ControlAero3DConfig
        from flapping_bot.analysis.pure_rl_fixed_action_reward_validation import _configure_robot_asset

        self.out = out
        cfg = FlappingBotStraightFlightDeLaurierMeasuredPureRLEnvCfg()
        cfg.seed = 29
        cfg.scene.num_envs = num_envs
        cfg.scene.env_spacing = 30.0
        cfg.sim.device = "cpu"
        cfg.randomize_straight_line_heading = cfg.randomize_flap_phase_at_reset = False
        cfg.teacher_guidance_enabled = cfg.wind_enabled = cfg.wind_ou_enabled = False
        cfg.freeze_steps_after_reset = 0
        cfg.height_cmd = 20.0
        cfg.control_aero_3d = ControlAero3DConfig(
            backend="I3D", sections_per_wing=10, twist_amplitude_deg=35.0
        )
        cfg.delaurier_wing_geom_csv = ROOT / "outputs_DeLaurier/right_wing_te_fit_poly5_gap50.csv"
        _configure_robot_asset(
            cfg,
            asset_path=ROOT
            / "source/isaaclab_assets/data/flapping_bot/robots/flap_robot_552/urdf/flap_robot_552.urdf",
            usd_dir=out / "assets",
        )
        cfg.robot.spawn.activate_contact_sensors = True
        e = self.e = FlappingBotStraightFlightEnv(cfg)
        e.reset()
        self.n = e.num_envs
        self.dt = float(e.physics_dt)
        self.age = torch.zeros(self.n, dtype=torch.long)
        r = e._robot
        self.contact = r._physics_sim_view.create_rigid_contact_view(
            "/World/envs/env_*/Robot/(" + "|".join(r.body_names) + ")", filter_patterns=[]
        )
        assert self.contact.sensor_count == self.n * len(r.body_names), (
            self.contact.sensor_count,
            r.body_names,
        )
        self.ids = [int(e._base_body_ids[0]), *map(int, e._wing_body_ids)]
        self.mass = r.root_physx_view.get_masses()
        self.tau = e._ideal_inverse_phase_cfg.frequency_time_constant_s
        self.freq = dict(minimum_frequency_hz=cfg.min_flap_hz, maximum_frequency_hz=cfg.max_flap_hz)
        j = [e._IDX_RUDDER, e._IDX_LEFT_TAIL, e._IDX_RIGHT_TAIL]
        self.tail = dict(lower_limit_rad=e._joint_lower_limits[j], upper_limit_rad=e._joint_upper_limits[j])
        self.x = frozen() if reference is None else reference["best"]
        self.base = torch.tensor(
            [self.x[2], *np.deg2rad(np.array(self.x)[[3, 5, 4]])], dtype=torch.float32
        ).repeat(self.n, 1)
        protocol = json.loads((OLD / "protocol.json").read_text()) if reference is None else reference["old"]
        assert self.dt == protocol["dt"] and cfg.decimation == 8 and cfg.use_pure_rl_curriculum1_reward
        assert e._pure_rl_spatial_stage is None and e._pure_rl_longitudinal_stage is None
        meta = dict(
            old=protocol,
            best=self.x,
            cases=CASES,
            reasons=REASONS,
            ids=self.ids,
            body=r.body_names,
            mass=self.mass[0],
            inertia=r.root_physx_view.get_inertias()[0],
            com=r.root_physx_view.get_coms()[0],
            origins=e.scene.env_origins,
            tail=e._tail_model.cfg,
            drive=e._ideal_inverse_phase_cfg,
            tau=self.tau,
            termination=e._pure_rl_termination_cfg,
            timeout_step=e.max_episode_length - 1,
            active=e._native_holonomic.get_active_joint_count(),
            gravity=cfg.sim.gravity,
            geometry=[
                dict(chord=g.chord_m, width=g.width_m, start=g.edge_start_w_m, end=g.edge_end_w_m)
                for g in e._control_aero_kinematics.local
            ],
            config={
                k: v
                for k, v in vars(cfg).items()
                if k.startswith(
                    (
                        "virtual",
                        "tail",
                        "wing",
                        "frequency",
                        "act_",
                        "wind",
                        "randomize",
                        "reset",
                        "freeze",
                        "teacher_guidance",
                        "control_aero",
                        "delaurier_wing_geom",
                        "min_flap",
                        "max_flap",
                        "action_interface",
                    )
                )
            },
            spawn=cfg.robot.spawn,
            actuators=cfg.robot.actuators,
            paths={
                k: getattr(v, "__file__", None)
                for k, v in sys.modules.items()
                if k.split(".")[-1]
                in (
                    "torch",
                    "isaaclab",
                    "articulation_data",
                    "straight_flight_env",
                    "control_aero_3d",
                    "control_aero_kinematics",
                    "ideal_inverse_dynamics_phase_drive",
                    "ullt_twist",
                    "_native",
                    "action_contract",
                )
            },
        )
        (out / "plant.json").write_text(
            json.dumps(meta, default=lambda v: v.tolist() if torch.is_tensor(v) else str(v), indent=2)
        )
        # Observe the arguments actually delivered, without changing the production call.
        sample = e._control_aero_kinematics.sample

        def observe(*args):
            self.args = args
            self.motion = sample(*args)
            return self.motion

        self.sample = sample
        e._control_aero_kinematics.sample = observe
        write = r.set_external_force_and_torque

        def capture(**kw):
            assert kw["body_ids"] == self.ids and not kw["is_global"]
            self.link = torch.cat((kw["forces"], kw["torques"]), -1).clone()
            return write(**kw)

        r.set_external_force_and_torque = capture

    def reset(self, ids=None):
        e = self.e
        c = e.cfg
        if ids is not None:
            ids = list(map(int, ids))
        (
            c.reset_forward_speed_mps,
            c.reset_pitch_deg,
            c.reset_flap_hz,
            c.reset_elevon_pitch_deg,
            c.reset_rudder_deg,
            c.reset_elevon_roll_deg,
        ) = self.x
        if ids is None:
            ids = range(self.n)
            e._sim_step_counter = e.common_step_counter = 0
        for i in ids:
            e._reset_idx(torch.tensor([i]))
            self.age[i] = 0
        # A global write on partial reset would enqueue the neighbours' previous forces twice.
        if len(ids) == self.n:
            e.scene.write_data_to_sim()
        e.scene.update(dt=self.dt)
        self.args = self.motion = self.link = None
        assert torch.allclose(
            codec(self.base, self.freq, self.tail)[0][list(ids)], e._actions[list(ids)], atol=2e-7
        )
        return self.state()

    def state(self):
        e = self.e
        d = e._robot.data
        w, x, y, z = d.root_quat_w.unbind(1)
        angles = torch.stack(
            (
                torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
                torch.asin((2 * (w * y - z * x)).clamp(-1, 1)),
                torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
            ),
            1,
        )
        m = self.mass.double().unsqueeze(-1)
        return arrays(
            t=self.age.double() * self.dt,
            position=d.root_pos_w - e.scene.env_origins,
            velocity=d.root_lin_vel_w,
            link_velocity=d.root_link_lin_vel_w,
            root_com=d.root_com_pos_w - e.scene.env_origins,
            system_com=(m * (d.body_com_pos_w - e.scene.env_origins[:, None])).sum(1) / m.sum(1),
            momentum=(m * d.body_com_lin_vel_w).sum(1),
            body_velocity=d.root_lin_vel_b,
            air=d.root_lin_vel_b,
            omega=d.root_ang_vel_b,
            quat=d.root_quat_w,
            euler=angles,
            wind=e._wind_w,
            phase=e._phase,
            frequency=e._freq,
            joint=d.joint_pos[:, e._joint_ids],
            joint_velocity=d.joint_vel[:, e._joint_ids],
            history=torch.cat((e._actions, e._act_cmd, e._act_lpf), 1),
            episode=e.episode_length_buf,
        )

    def loads(self, u, a, decoded, alpha):
        e = self.e
        d = e._robot.data
        from isaaclab.utils.math import matrix_from_quat

        l = e._debug_control_aero_loads
        R = matrix_from_quat(d.root_quat_w).transpose(1, 2)
        P = d.body_com_pos_w[:, self.ids]
        Q = d.body_link_quat_w[:, self.ids]
        arm = (R[:, None] @ (P - P[:, :1]).unsqueeze(-1)).squeeze(-1)
        applied = transform(R[:, None] @ matrix_from_quat(Q), arm, self.link[:, :, :3], self.link[:, :, 3:])
        tail = torch.cat((e._debug_last_tail_force_b, e._debug_last_tail_moment_b_about_base_com_nm), 1)
        total = torch.cat((e._debug_last_force_b, e._debug_last_torque_b), 1)
        # Compare only relative-motion AM at the same state.
        used = self.args[8]

        def added(motion):
            g, _, relative = motion
            f, c = added_mass_wrench(g, relative, ULLTConfig())
            m = c + torch.linalg.cross(g.three_quarter_chord_w_m - P[:, :1], f)
            return torch.cat(
                [v.reshape(self.n, 2, 10, 3).sum(2) @ R.transpose(1, 2) for v in (f, m)], 2
            ).flip(1)

        am = added(self.motion)
        alt = (
            added(self.sample(*self.args[:8], alpha, *self.args[9:])) if not torch.equal(used, alpha) else am
        )
        qdd = e._wing_amp * (alpha * self.args[6].cos() - self.args[7].square() * self.args[6].sin())
        return arrays(
            request=u,
            normalized=a,
            decoded=decoded,
            clipped=(mix(u) - decoded).abs() > 1e-6,
            target=torch.stack(
                (e._requested_frequency_hz, e._rudder_cmd, e._left_elevon_cmd, e._right_elevon_cmd), 1
            ),
            governor=e._applied_frequency_hz,
            limited=e._frequency_governor_limited,
            link=self.link,
            link_com=P,
            link_quat=Q,
            parts=torch.stack((applied[:, 1], applied[:, 2], tail, applied[:, 0] - tail), 1),
            total=total,
            force_world=(R.transpose(1, 2) @ total[:, :3, None]).squeeze(-1),
            gamma=l.gamma,
            induced=l.induced,
            condition=l.condition,
            residual=l.residual,
            section_sum=torch.cat(
                [v.reshape(self.n, 2, 10, 3).sum(2) @ R.transpose(1, 2) for v in (l.force, l.moment)], 2
            ).flip(1),
            am=am,
            am_current=alt,
            analytic=alpha,
            twist=used,
            flap=e._phase_acceleration_rad_s2,
            qdd=self.args[-1][:, 1],
            qdd_expected=qdd,
        )

    def observe(self):
        """Instantaneous ideal channels only. No sensor latency/noise model."""
        x = self.state()
        return {k: x[k] for k in ("t", "quat", "omega", "velocity", "joint", "frequency")}

    def step(self, u):
        """Advance now, even if the caller discards the diagnostics."""
        return list(self._interval(u))

    def _interval(self, u):
        """One 60 Hz interval. Return eight (input/load, next state) pairs."""
        e = self.e
        u = torch.as_tensor(u, dtype=torch.float32).expand(self.n, 4)
        a, decoded = codec(u, self.freq, self.tail)
        e._pre_physics_step(a)
        for k in range(8):
            alpha = 2 * math.pi * ((e._phase_throttle * e.cfg.max_flap_hz - e._freq) / self.tau)
            e._sim_step_counter += 1
            e._apply_action()
            load = self.loads(u, a, decoded, alpha)
            e.scene.write_data_to_sim()
            e.sim.step(render=False)
            e.scene.update(dt=self.dt)
            self.age += 1
            if k == 7:
                e.episode_length_buf += 1
                e.common_step_counter += 1
            state = self.state()
            contact = self.contact.get_net_contact_forces(dt=self.dt).reshape(self.n, -1, 3)
            flags = np.zeros((self.n, len(REASONS)), bool)
            if k == 7:
                done, timeout = e._get_dones()
                flags[:, :5] = torch.stack(
                    [getattr(e, "_eval_pure_rl_" + s + "_termination") for s in REASONS[:4]] + [timeout], 1
                ).numpy()
                assert np.array_equal(flags[:, :4].any(1), done.numpy())
            flags[:, 5] = contact.abs().amax((1, 2)).numpy() > 0
            flags[:, 6] = ~np.logical_and.reduce(
                [np.isfinite(v.reshape(self.n, -1)).all(1) for v in (*state.values(), *load.values())]
            )
            yield dict(load, flags=flags, contact_force=contact.numpy().copy()), state

    def run(self, name, steps, delta=None, cycles=None, start_s=None, width=30, command=None):
        t = time.monotonic()
        states = [self.reset()]
        baseline = (
            self.base
            if command is None
            else torch.as_tensor(command, dtype=torch.float32).expand_as(self.base)
        )
        if delta is not None:
            delta = torch.as_tensor(delta, dtype=torch.float32)
        inputs = []
        onset = None
        try:
            for i in range(steps):
                if onset is None and (
                    (
                        cycles is not None
                        and states[-1]["phase"][0] - states[0]["phase"][0] >= cycles * 2 * math.pi
                    )
                    or (start_s is not None and i / 60 >= start_s)
                ):
                    onset = i
                u = baseline if onset is None or i >= onset + width else baseline + delta
                for load, state in self._interval(u):
                    inputs.append(load)
                    states.append(state)
                    if load["flags"][:, 5:].any():
                        raise RuntimeError(str(load["flags"]))
                if onset is not None and i + 1 == onset + width + 60:
                    break
        except Exception:
            (self.out / (name + ".error")).write_text(traceback.format_exc())
            raise
        finally:
            data = {
                key: np.stack([row[key] for row in rows])
                for rows in (states, inputs)
                if rows
                for key in rows[0]
            }
            np.savez(self.out / name, onset=-1 if onset is None else onset, **data)
            print(name, len(inputs), onset, time.monotonic() - t, flush=True)


def main(out, short):
    torch.set_num_threads(1)
    sim = Native(out)
    delta = torch.zeros_like(sim.base)
    for j, a in enumerate([0.2, *([math.radians(2)] * 3)]):
        delta[2 + 2 * j, j] = a
        delta[3 + 2 * j, j] = -a
    first = sim.reset()
    sim.run("pulse", 150, delta, cycles=3)
    sim.reset()
    sim.step(sim.base + delta)
    before = sim.state()
    idx = [2, 4, 6, 8]
    after = sim.reset(idx)
    advanced = sim.step(sim.base)[-1][1]
    sim.reset()
    sim.step(sim.base + delta)
    control = sim.step(sim.base)[-1][1]
    other = np.delete(np.arange(sim.n), idx)
    errors = {
        group: {k: float(np.max(abs(after[k][ids] - ref[k][ids]))) for k in ref}
        for group, ids, ref in [("reset", idx, first), ("untouched", other, before)]
    }
    errors["next_control"] = {k: float(np.max(abs(advanced[k][other] - control[k][other]))) for k in control}
    (out / "reset.json").write_text(json.dumps(errors, indent=2))
    assert all(max(v.values()) == 0 for v in errors.values()), errors
    sim.run("eight", 129)
    if not short:
        sim.run("repeat", 129)
        sim.run("long", 600)
    sim.e.close()
