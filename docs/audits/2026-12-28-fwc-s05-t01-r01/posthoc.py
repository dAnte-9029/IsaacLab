"""Isolated measured-drive diagnostic. Never imported by training or evaluation."""
import torch
from score import *
from flapping_bot.direct.flapping_bot import straight_flight_env as env
from flapping_bot.physics.ideal_inverse_dynamics_phase_drive import (
    IdealFrequencyPhaseState,IdealFrequencyPhaseStep,compute_opposed_wing_kinematics)
from scipy.interpolate import CubicSpline


def measured(tasks):
    series=[]
    for i,*_ in tasks:
        r=g.loc[i]
        e=flight(r.key)['e']
        t=(clock(e)-r.t)*1e-6
        ok=(t>=-.04)&(t<=.54)
        count=e.total_count.values[ok]/(4096*r.ratio)
        spline=CubicSpline(t[ok],count)
        grid=np.arange(241)/480
        phi=spline(grid)-spline(0)+data[i]['phi']
        series.append(np.c_[phi,spline(grid,1),spline(grid,2)])
    series=torch.tensor(np.stack(series,axis=1)*2*np.pi,dtype=torch.float32)
    counter=iter(range(240))

    def step(*,state,throttle_01,physics_dt_s,config,left_joint_mid_rad,right_joint_mid_rad):
        j=next(counter)
        def kin(p,v,a):
            return compute_opposed_wing_kinematics(phase_rad=p,phase_rate_rad_s=v,phase_acceleration_rad_s2=a,
                amplitude_rad=config.amplitude_rad,left_joint_mid_rad=left_joint_mid_rad,right_joint_mid_rad=right_joint_mid_rad)
        p,v,a=series[j].unbind(1)
        if not j:
            v=state.frequency_hz*(2*np.pi)
        pn,vn,an=series[j+1].unbind(1)
        return IdealFrequencyPhaseStep(next_state=IdealFrequencyPhaseState(phase_rad=pn,frequency_hz=vn/(2*np.pi)),
            kinematics=kin(p,v,a),next_kinematics=kin(pn,vn,an),target_frequency_hz=vn/(2*np.pi),
            frequency_rate_hz_s=a/(2*np.pi),phase_rate_rad_s=v,phase_acceleration_rad_s2=a)
    env.step_ideal_frequency_phase=step
