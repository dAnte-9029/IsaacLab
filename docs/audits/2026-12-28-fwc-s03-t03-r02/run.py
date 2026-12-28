import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument('job', choices=['support']+[f'{v}-{m}' for v in (8.7,9.25) for m in ('base','ramp','final')])
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
out = Path('logs/fwc_r02')/args.job
out.mkdir(parents=True)
args.device, args.headless = 'cpu', True
args.kit_args = (f"--ext-folder {Path.cwd()}/source/flapping_bot/native_extensions "
                 "--enable omni.flapping_bot.holonomic_constraint")
app = AppLauncher(args).app


def run():
    import numpy as np
    import torch
    from c1a_native import Plant
    from check import candidate
    from mirror import initial, mirror
    from c1c import Guidance
    torch.set_num_threads(1)
    support = args.job == 'support'
    if support:
        from support import seeds
        from t04_model import reaction
        x, ext = seeds()
    else:
        speed, mode = args.job.split('-')
        speed = float(speed)
        x = initial(speed, mode)
    sim = Plant(out, len(x))
    e = sim.e
    e._tail_model = candidate(e._tail_model, e.cfg.tail_aero_deflection_source)
    original = e._tail_model.compute_wrench
    seen = []

    def capture(**kw):
        if not seen:
            actual = e._robot.data.joint_pos[:,e._joint_ids[2:]]
            for i,k in enumerate(['rudder_rad','left_elevon_rad','right_elevon_rad']):
                torch.testing.assert_close(kw[k].reshape(-1),actual[:,i],rtol=0,atol=2e-7)
            seen.append(e._tail_model.version)
        return original(**kw)

    e._tail_model.compute_wrench = capture
    if support:
        reaction(sim)
        sim.full = True
        sim.ext = torch.tensor(ext, dtype=torch.float32)
        sim.init(x)
        sim.advance(52, 'run')
        np.savetxt(out/'errors',sim.errors.numpy())
    else:
        e.cfg.episode_length_s = 31.
        assert e.max_episode_length-1 == 1859
        sim.init(x)
        law = Guidance(speed, mirror(sim.u.numpy()))
        states, inputs, demands = [sim.state()], [], []
        for n in range(1800 if mode == 'base' else 1200):
            u, raw = law.control(states[-8:], mode, n)
            demands.append(raw)
            for load, state in sim._interval(torch.as_tensor(mirror(u), dtype=sim.u.dtype)):
                states.append(state)
                inputs.append({k:load[k] for k in ('request','target','clipped','flags','limited')})
            if n%300 == 299:
                print('seconds', (n+1)/60, flush=True)
        np.savez(out/'run', raw=demands, **{k:np.stack([r[k] for r in rows])
                                           for rows in (states, inputs) for k in rows[0]})
    assert seen == ['G']
    with np.load(out/'run.npz') as z:
        assert all(np.isfinite(z[k]).all() for k in z.files)
        assert len(z['phase']) == 1+8*(52 if support else n+1)
    (out/'DONE').write_text('G actual_joint_position')
    e.close()


try:
    run()
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close(skip_cleanup=True)
