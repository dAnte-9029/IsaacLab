"""Synchronous CPU PhysX. Only command tapes and initial conditions enter this module."""
from pathlib import Path
import argparse, json
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser()
p.add_argument('stage',choices=['check','pilot','fit','eval','extra','drive'])
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
args.device,args.headless='cpu',True
args.kit_args=(f"--ext-folder {Path.cwd()}/source/flapping_bot/native_extensions "
               "--enable omni.flapping_bot.holonomic_constraint")
app=AppLauncher(args).app

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from interface import Batch
from c0_native import arrays
from index import L,OUT

N=60
out=L/args.stage
out.mkdir(exist_ok=True)
b=Batch(out,8.7,'base',N)
s=b.sim
e=s.e
d=e._robot.data
ids=e._joint_ids
assert [e._IDX_LEFT_WING,e._IDX_RIGHT_WING,e._IDX_RUDDER,e._IDX_LEFT_TAIL,e._IDX_RIGHT_TAIL]==list(range(5))
assert s.tau==.0375 and e.cfg.tail_elevator_bias_deg==0
print('CONFIG',s.tail,s.freq,e._wing_amp,e._wing_mid_L,d.body_com_pos_b[0,0],s.mass[0],flush=True)
def loads(u,a,decoded,alpha):
    actual=torch.stack([e._debug_last_actual_rudder_rad,e._debug_last_actual_left_elevon_rad,e._debug_last_actual_right_elevon_rad],1)
    assert torch.equal(actual,d.joint_pos[:,ids[2:]])
    return arrays(total=torch.cat([e._debug_last_force_b,e._debug_last_torque_b],1),
                  tail=torch.cat([e._debug_last_tail_force_b,e._debug_last_tail_moment_b_about_base_com_nm],1),
                  actual=actual,target=e._joint_targets,alpha=e._phase_acceleration_rad_s2,
                  constraint=torch.stack([e._q_cmd,e._qd_cmd],1),limited=e._frequency_governor_limited,
                  decoded=decoded)
s.loads=loads

def run(tape):
    states=[s.state()]
    forces=[]
    for u in tape:
        s.u=torch.as_tensor(u,dtype=torch.float32)
        for load,state in s._interval(s.u):
            states.append(state)
            forces.append(load)
    z={k:np.stack([v[k] for v in seq]) for seq in (states,forces) for k in seq[0]}
    np.testing.assert_array_equal(z['actual'],z['joint'][:-1,:,2:])
    return z

def snap(name):
    path=out/(name+'.npz')
    s.snapshot(path)
    return path

def inject(root,phi,f):
    # link pose, root COM velocity, world angular velocity
    robot=e._robot
    phase=torch.tensor(phi*2*np.pi,dtype=torch.float32)
    freq=torch.tensor(f,dtype=torch.float32)
    rate=2*np.pi*freq
    for dst,src in [(e._phase,phase),(e._freq,freq),(e._ideal_inverse_phase_state.phase_rad,phase),
                    (e._ideal_inverse_phase_state.frequency_hz,freq),
                    (e._phase_acceleration_rad_s2,2*np.pi*(e._applied_frequency_hz-freq)/s.tau)]:
        dst.copy_(src)
    q=e._wing_amp*phase.sin()
    v=e._wing_amp*rate*phase.cos()
    j=d.joint_pos.clone()
    w=d.joint_vel.clone()
    j[:,ids[0]]=e._wing_mid_L+q
    j[:,ids[1]]=e._wing_mid_R-q
    w[:,ids[0]]=v
    w[:,ids[1]]=-v
    e._joint_targets[:,:2]=j[:,ids[:2]]
    e._q_cmd,e._qd_cmd=q,v
    robot.write_root_state_to_sim(torch.as_tensor(root,dtype=torch.float32))
    robot.write_joint_state_to_sim(j,w)
    e._native_holonomic.set_targets(e._native_holonomic_joint_paths,j[:,ids[0]].tolist(),v.tolist())
    # No extra scene write between physics steps.
    e.scene.update(dt=s.dt)

def rootstate():
    return torch.cat([d.root_pos_w,d.root_quat_w,d.root_lin_vel_w,d.root_ang_vel_w],1).numpy().copy()

def compare(a,c,rev=False):
    rows=[]
    for j in [1,2,48,96,240]:
        row={'step':j}
        for k in 'euler velocity omega joint joint_velocity phase accel total tail constraint actual'.split():
            y=c[k][:j+(len(c[k])==241)]
            if rev:y=y[:,::-1]
            row[k]=float(np.max(abs(a[k][:len(y)]-y)))*(180/np.pi if k=='euler' else 1)
        rows.append(row)
    return rows

def check():
    archive=np.load('logs/fwc_r02/8.7-base/run.npz')['request'][::8]
    u=np.resize(archive[:1,:1],(70,N,4)).copy()
    u[:]=archive[:70,:1]
    # A second accepted command prefix, paired duplicates in each half
    alt=np.load('logs/fwc_r02/8.7-final/run.npz')['request'][::8]
    u[:,N//2:]=alt[:70,:1]
    b.reset()
    history=run(u[:40])
    path=snap('truth')
    root=rootstate()
    phi=history['phase'][-1]/(2*np.pi)
    f=history['frequency'][-1]
    print('cut',phi[0],history['joint_velocity'][-1,0],flush=True)
    a=run(u[40:])
    s.restore(path)
    c=run(u[40:])
    result={'restore':compare(a,c)}
    b.reset()
    run(u[:40,::-1].copy())
    result['swap']=compare(a,run(u[40:,::-1].copy()),True)
    result['duplicate']=compare(a,{k:np.repeat(v[:,::2],2,axis=1) for k,v in a.items()})
    for mode in ['memory','async']:
        x=b.x.copy()
        x[:,9]=history['frequency'][80]
        x[:,10:]=np.degrees(u[10,:,1:])
        s.init(x)
        run(u[10:40])
        rr=root.copy()
        if mode=='async':
            rr[:,3:7]=history['quat'][-10]
            rr[:,7:10]=history['velocity'][-5]
            rr[:,10:]=R.from_quat(np.roll(rr[:,3:7],-1,axis=1)).apply(history['omega'][-5])
            f=history['frequency'][-9]
            turns=np.unwrap(history['phase'],axis=0)/(2*np.pi)
            counts=np.rint(turns*4096*7.909090996)
            phi=(counts[-9]/(4096*7.909090996)+f*8/480)%1
        inject(rr,phi,f)
        result[mode]=compare(a,run(u[40:]))
    result['flags']=int(a['flags'].sum()+c['flags'].sum())
    print(result,flush=True)
    (out/'test.json').write_text(json.dumps(result,indent=2))

try:
    if args.stage=='check':check()
    else:
        from execute import execute
        execute(b,run,snap,inject,rootstate,args.stage)
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    b.close()
    app.close(skip_cleanup=True)
