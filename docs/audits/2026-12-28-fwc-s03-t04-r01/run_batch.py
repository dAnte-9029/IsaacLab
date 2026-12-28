import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument('speed', type=float, choices=(8.7,9.25))
p.add_argument('variant', choices=('S0','Q','E+','E-','Qr'))
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
out = Path('logs/fwc_t04_r01')/f'{args.speed}_{args.variant}'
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
    from mirror import initial, OUT
    from intervene import Law
    torch.set_num_threads(1)
    speed = args.speed
    mode = 'ramp' if args.variant == 'Qr' else 'final'
    x = initial(speed,mode)
    sim = Plant(out,len(x))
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
    e.cfg.episode_length_s = 31.
    assert e.max_episode_length-1 == 1859
    sim.init(x)
    law = Law(speed,sim.u.numpy().copy(),args.variant.rstrip('r'))
    states, inputs, controls = [sim.state()], [], []
    for n in range(1200):
        u, raw, obs, used, pre_gain = law.command(states[-8:],mode,n)
        controls.append(dict(raw=raw,obs=obs,used=used,pre_gain=pre_gain))
        for load, state in sim._interval(torch.as_tensor(u,dtype=sim.u.dtype)):
            states.append(state)
            inputs.append({k:load[k] for k in ('request','target','clipped','flags','limited')})
        if n%300 == 299:
            assert seen == ['G'] and len(states)==8*(n+1)+1
            path = out/f'part{n//300}.npz'
            rows = (states[-2401:],inputs[-2400:],controls[-300:])
            data = {k:np.stack([r[k] for r in group]) for group in rows for k in group[0]}
            np.savez(path,**data)
            with np.load(path) as z:
                for k,a in data.items():
                    assert np.isfinite(a).all() and np.array_equal(z[k],a)
            if n == 299:
                with np.load(OUT/f'{speed}-{mode}'/'run.npz') as b:
                    for k in ('position','phase','joint','raw','request','history'):
                        print(k,np.max(abs(data[k]-b[k][:len(data[k])])))
            print('verified',n+1,flush=True)
    (out/'DONE').write_text('G actual_joint_position')
    e.close()


try:
    run()
finally:
    app.close(skip_cleanup=True)
