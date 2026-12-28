import argparse
import json
from pathlib import Path
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument('job')
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
out = Path('logs/fwc_s04_t03')/args.job
args.device, args.headless = 'cpu', True
args.kit_args = (f"--ext-folder {Path.cwd()}/source/flapping_bot/native_extensions "
                 "--enable omni.flapping_bot.holonomic_constraint")
app = AppLauncher(args).app


def run():
    import numpy as np
    import torch
    from c1a_native import Plant
    from check import candidate
    from mirror import initial
    from online import Loop, GROUPS, D
    assert args.job in GROUPS and (D/'pre.csv').exists()
    out.mkdir()
    torch.set_num_threads(1)
    v,m,b = args.job.split('-')
    v = float(v)
    x = initial(v,m)
    sim = Plant(out,len(x))
    e = sim.e
    assert e.cfg.tail_aero_deflection_source == 'actual_joint_position'
    e._tail_model = candidate(e._tail_model,'actual_joint_position')
    original = e._tail_model.compute_wrench
    seen = []

    def capture(**kw):
        if not seen:
            ids = e._joint_ids[2:]
            actual = e._robot.data.joint_pos[:,ids]
            record = dict(version=e._tail_model.version,source=e.cfg.tail_aero_deflection_source)
            assert record['version']=='G'
            for i,k in enumerate(['rudder_rad','left_elevon_rad','right_elevon_rad']):
                torch.testing.assert_close(kw[k].reshape(-1),actual[:,i],rtol=0,atol=2e-7)
                j = int(ids[i])
                record[k] = [j,e._robot.joint_names[j],actual[:,i].tolist(),kw[k].reshape(-1).tolist()]
            (out/'force.json').write_text(json.dumps(record))
            seen.append(True)
        return original(**kw)

    e._tail_model.compute_wrench = capture
    e.cfg.episode_length_s = 31.
    assert e.max_episode_length-1 == 1859
    sim.init(x)
    laws = [Loop(v,m,i,b) for i in range(len(x))]
    np.testing.assert_array_equal(sim.u.numpy(),np.stack([law.trim for law in laws]))
    states,inputs,controls = [sim.state()],[],[]
    for n in range(1800 if m=='base' else 1200):
        rows = [law.step(states[-8:]) for law in laws]
        ctl = {k:np.stack([row[k] for row in rows]) for k in rows[0]}
        controls.append(ctl)
        for load,state in sim._interval(torch.as_tensor(ctl['received'],dtype=sim.u.dtype)):
            states.append(state)
            inputs.append({k:load[k] for k in ('request','target','clipped','flags','limited')})
        if n%300==299:
            assert seen and len(states)==8*(n+1)+1
            print('seconds',(n+1)//60,flush=True)
    data = {k:np.stack([s[k] for s in rows]) for rows in (states,inputs,controls) for k in rows[0]}
    np.savez(out/'run',**data)
    with np.load(out/'run.npz') as z:
        for k,a in data.items():
            assert np.array_equal(z[k],a,equal_nan=True)
            if k!='window':
                assert np.isfinite(a).all()
        np.testing.assert_array_equal(z['received'].repeat(8,0),z['request'])
        assert not z['wind'].any()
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
