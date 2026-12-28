"""One 60 Hz servo interval and a separate forced geometry readout."""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.device, a.headless = "cpu", True
out = Path(__file__).resolve().parent / "local"
out.mkdir()
a.kit_args = (f"--ext-folder {Path.cwd()}/source/flapping_bot/native_extensions "
              "--enable omni.flapping_bot.holonomic_constraint")
app = AppLauncher(a).app


def run():
    import numpy as np
    import torch
    import omni.usd
    from c1a_native import Plant, codec, X0

    plant = Plant(out, 11)
    e = plant.e
    robot = e._robot
    view = robot.root_physx_view
    names = ['left_tail', 'right_tail', 'rudder']
    ids = [robot.body_names.index(n) for n in ['base_link'] + names]
    joints = [robot.joint_names.index(n) for n in names]
    print(robot.body_names, robot.joint_names, e._joint_ids, plant.tail,
          e.cfg.tail_aero_deflection_source, e.cfg.tail_elevator_bias_deg, flush=True)
    for prim in omni.usd.get_context().get_stage().Traverse():
        if '/env_0/' in str(prim.GetPath()) and prim.GetTypeName() == 'PhysicsRevoluteJoint':
            print(prim.GetPath(), [(k.GetName(), str(k.Get())) for k in prim.GetAttributes()
                  if k.GetName().startswith('physics:')], flush=True)
    x = np.tile(X0, (11, 1))
    x[:, :9] = 0
    x[:, 0] = 8.7
    x[:, 10:] = 0
    plant.init(x)
    x[1:, 10:] = np.repeat([[.5,.5,0],[.5,-.5,0],[0,0,1],[1,0,0],[0,1,0]], 2, 0)
    x[2::2, 10:] *= -1
    u = plant.u.clone()
    u[:, 1:] = torch.tensor(np.radians(x[:, 10:]))
    act, decoded = codec(u, plant.freq, plant.tail)
    data = dict(action=act.numpy().copy(), decoded=decoded.numpy().copy(), ids=ids, joints=joints)
    original = e._tail_model.compute_wrench
    inputs = {}

    def capture(**kw):
        inputs.update({k: v.clone() for k, v in kw.items()})
        return original(**kw)

    e._tail_model.compute_wrench = capture

    def sample(tag):
        e._sim_step_counter += 1
        e._apply_action()
        for key, val in dict(pose=view.get_link_transforms()[:, ids],
                             com=robot.data.body_com_pos_w[:, ids],
                             offset=robot.data.body_com_pos_b[:, ids],
                             q=view.get_dof_positions()[:, joints],
                             target=e._joint_targets[:, [3,4,2]],
                             arg=torch.stack([inputs[k+'_rad'] for k in
                                              ['left_elevon','right_elevon','rudder']], 1)).items():
            data[tag+key] = val.numpy().copy()

    e._pre_physics_step(act)
    for i in range(8):
        sample(str(i))
        e.scene.write_data_to_sim()
        e.sim.step(render=False)
        e.scene.update(dt=plant.dt)
    e._pre_physics_step(act)
    sample('8')
    plant.init(x)
    robot._physics_sim_view.update_articulations_kinematic()
    e.scene.update(dt=plant.dt)
    e._pre_physics_step(act)
    sample('static')
    np.savez(out/'poses.npz', **data)
    print('SAVED', flush=True)


try:
    run()
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close(skip_cleanup=True)
