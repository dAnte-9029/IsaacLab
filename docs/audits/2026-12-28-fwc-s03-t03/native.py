import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('mode',choices=['8.7','9.25','pulse'])
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
out = Path(__file__).resolve().parent/'local'/'run'/args.mode
out.mkdir(parents=True)
args.device, args.headless = 'cpu', True
args.kit_args = (f"--ext-folder {Path.cwd()}/source/flapping_bot/native_extensions "
                 "--enable omni.flapping_bot.holonomic_constraint")
app = AppLauncher(args).app


def run():
    import json
    import numpy as np
    import torch
    from c1a_native import Plant, command, codec
    from check import candidate, OUT
    torch.set_num_threads(1)
    pulse = args.mode=='pulse'
    speeds = json.loads((OUT/'local/eligible.json').read_text()) if pulse else [args.mode]
    X, starts, delta = [], [], []
    for v in speeds:
        spec = json.loads((OUT.parent/f'2026-12-22-c1a/{v}.json').read_text())
        x = np.array(spec['x'])
        np.testing.assert_allclose(command(x),spec['command'],atol=1e-14,rtol=0)
        x[10:] *= -1
        for j in range(4 if pulse else 1):
            for k in range(7 if pulse else 1):
                X.append(x)
                starts.append(j*4)
                d = np.zeros(4)
                if k:
                    d[(k+1)//2] = np.radians(1 if k%2 else -1)
                delta.append(d)
    sim = Plant(out,len(X))
    e = sim.e
    e._tail_model = candidate(e._tail_model,e.cfg.tail_aero_deflection_source)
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
    sim.full = True
    sim.init(np.array(X))
    from c1a_native import MEM
    np.savez(out/'init.npz',**{k:getattr(e,k).numpy() for k in MEM})
    start = sim.state()
    assert not start['phase'].any()
    if not pulse:
        for k in ('position','velocity','quat','omega','joint','joint_velocity','history','frequency','governed','throttle','accel'):
            val = np.array(spec['measured_start'][k])
            if k.startswith('joint'):
                val[2:] *= -1
            if k=='history':
                val.reshape(3,4)[:,1:] *= -1
            np.testing.assert_allclose(start[k][0],val,atol=3e-7,rtol=0,err_msg=k)
        target = np.array(spec['measured_start']['target'])*[1,-1,-1,-1]
        np.testing.assert_allclose(codec(sim.u,sim.freq,sim.tail)[1][0],target,atol=3e-7,rtol=0)
        sim.advance(600,'flight')
    else:
        rows,loads = [start],[]
        starts = np.array(starts)
        for t in range(72):
            du = np.array(delta)*((t>=starts)&(t<starts+12))[:,None]
            for l,s in sim._interval(sim.u+torch.tensor(du,dtype=torch.float32)):
                rows.append(s)
                loads.append(l)
        np.savez(out/'flight',starts=starts,**{k:np.stack([r[k] for r in data])
                                               for data in (rows,loads) for k in data[0]})
    assert seen==['G']
    (out/'version').write_text(seen[0])
    print('SAVED',flush=True)
    sim.e.close()


try:
    run()
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close(skip_cleanup=True)
