"""Offline B.3 diagnostics. The B.2 archive supplies only the matched Line base."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from c1a_math import ROOT, average, command, first, sections
from c1b_analyze import cycles, servo, state, score, rms, EVENTS, plt
from c1b2_analyze import recovery, COLS
from c1b3 import Joint, initial, targets, STEPS, LONG


def read(path):
    assert (path/"DONE").exists()
    with np.load(path/"run.npz") as raw:
        return dict(raw)


def valid(flags):
    stop = first(flags)
    return (stop-1, "+".join(np.array(EVENTS)[flags[stop-1]])) if stop else (len(flags), "none")


def settle(t, errors):
    bad = np.flatnonzero((abs(errors)>LONG).any(1))
    i = bad[-1]+1 if len(bad) else 0
    return t[i] if i<len(t) and t[-1]-t[i]>=5 else np.nan


def verify(z, speed, mode):
    cases, rows, shift = initial(speed, mode)
    steps = 360 if mode=="probe" else 1800
    assert z["flags"].shape == (8*steps,len(rows),len(EVENTS))
    for k, goal in [("position", np.c_[np.zeros(len(rows)),shift+[0,20]]),
                    ("velocity", rows[:,:3]), ("omega", rows[:,6:9]),
                    ("euler", np.radians(rows[:,3:6])), ("phase", 0)]:
        np.testing.assert_allclose(z[k][0],goal,atol=3e-6,rtol=0)
    assert not z["wind"].any()
    np.testing.assert_allclose(z["t"][:,0],np.arange(steps*8+1)/480,atol=1e-8)
    np.testing.assert_array_equal(z["flags"][7::8,:,EVENTS.index("cross_track")],
                                  abs(z["position"][8::8,:,1])>3)
    req = z["request"]
    np.testing.assert_array_equal(req,req[::8].repeat(8,0))
    np.testing.assert_allclose(req[:,:,3],command(rows[0])[3],atol=1e-7)
    np.testing.assert_allclose(z["target"][:,:,2:].mean(2),req[:,:,1],atol=1e-6)
    np.testing.assert_allclose(np.diff(z["target"][:,:,2:],axis=2)[:,:,0],-2*req[:,:,2],atol=1e-6)
    if mode=="ff":
        np.testing.assert_allclose(req[:,:,0],rows[0,9],atol=1e-6)
        np.testing.assert_allclose(req[:,:,1],np.radians(rows[0,10]),atol=1e-6)
    if mode=="joint":
        keys = "phase euler omega velocity position".split()
        law = Joint(speed,command(rows).astype("f"))
        for n in range(steps):
            samples = [{k:z[k][j] for k in keys} for j in range(max(0,n*8-7),n*8+1)]
            u = law.step(samples,targets(speed,cases,n))
            np.testing.assert_array_equal(u.astype("f"),req[n*8])
    return cases


def pulse(z, base, speed):
    names = "tas nose up_rate vz h y f sym".split()
    def channels(raw,i):
        y = state(raw,i)
        return np.c_[y[:,15:17],-np.degrees(y[:,10]),y[:,5],y[:,2],y[:,1],y[:,26],
                     np.degrees(raw["joint"][:,i,3:].mean(1))]
    b = channels(base,0)
    out = []
    be = sections(base["phase"][:,0])
    for i,case in enumerate(verify(z,speed,"probe")):
        n,event = valid(z["flags"][:,i])
        assert event=="none" and not base["flags"][:n,0].any()
        a = channels(z,i)
        edges = sections(z["phase"][:,i])
        phase = np.unwrap(z["phase"][:,i].astype(float))-np.unwrap(base["phase"][:n+1,0].astype(float))
        cmd = z["request"][:,i,:2]-base["request"][:n,0,:2]
        signal = (a-b[:n+1])[:,6+int(i>=2)]
        half = np.flatnonzero(abs(signal[480:]) >= (.06 if i<2 else .3))[0]/480
        for j,(l,r) in enumerate(zip(be,be[1:])):
            if r>n or j+1>=len(edges):
                break
            k = int(r)
            baseline = average(b,l,r)
            for kind,t,d in [("instant",k/480,a[k]-b[k]),
                             ("equal",r/480,average(a,l,r)-baseline),
                             ("phase",edges[j+1]/480,average(a,*edges[j:j+2])-baseline)]:
                out.append(dict(speed=speed,case=case,kind=kind,beat=j+1,t=t,base_t=r/480,
                                phase_rad=phase[k],half_s=half,df_cmd=cmd[480,0],
                                ds_cmd=np.degrees(cmd[480,1]),limited=z["limited"][:,i].mean(),
                                **dict(zip(names,d))))
    return out


def diagnostics(table,t0,t1,v,h,failed):
    t = table.t.to_numpy()
    inside = (np.r_[0,t[:-1]]>=t0)&(t<=t1)
    a = table[inside]
    t = t[inside]
    if not len(t):
        return dict(settle=np.nan)
    err = np.c_[a.avg_tas-v,a.avg_z-h,a.avg_vz]
    out = dict(settle=np.nan if failed else settle(t,err)-t0, end=t[-1])
    for key,x in zip("v h w nose roll yaw course y".split(),
                     np.c_[err,a.avg_nose,a.avg_roll,a.avg_yaw,a.avg_track,a.avg_y].T):
        tail = t>t[-1]-5
        out[key+"_peak_abs"] = max(abs(x))
        out[key+"_first"] = x[t<=t0+5].mean()
        out[key+"_last"] = x[tail].mean()
        out[key+"_pp"] = np.ptp(x[tail])
        if tail.sum()>1:
            out[key+"_trend"] = np.polyfit(t[tail],x[tail],1)[0]
    return out


def evaluate(z,i,speed,mode,case,results,steps,ax):
    ident = dict(speed=speed,mode=mode,case=case)
    n,event = valid(z["flags"][:,i])
    y = state({k:x[:n+1] for k,x in z.items()},i)
    if n < 2 or len(sections(z["phase"][:n+1,i])) < 2:
        results.append(dict(**ident,event=event,valid=n/480,passed10=False,passed30=False))
        return
    table = cycles(y,sections(z["phase"][:n+1,i]))
    x = initial(speed,"joint")[1][0]
    row = dict(**ident,event=event,valid=n/480,inj_tas=y[0,15]-np.linalg.norm(x[:3]),
               inj_h=y[0,2]-20,inj_y=y[0,1],inj_nose=y[0,16]+x[4],inj_vz=y[0,5]-x[2],
               body_w=y[0,14],body_u=y[0,12])
    for end in [10,30]:
        m,reason = valid(z["flags"][:480*end,i])
        a = table[table.t<=m/480]
        s = {}
        if len(a)>=6 and case not in STEPS:
            s = score(a,y[:m+1],speed,None if reason=="none" else m+1)
            del s["closure"]
            s["passed"] = s["hold"] and s["safety"]
        row.update({k+str(end):val for k,val in s.items()})
        row["line"+str(end)] = recovery(a.t.to_numpy(),a[COLS].to_numpy()) if reason=="none" else np.nan
        if case not in STEPS:
            d = diagnostics(a,0,end,speed,20,reason!="none")
            row["long"+str(end)] = d.pop("settle")
            if end==30:
                row.update(d)
    if case in STEPS:
        for start,end in [(5,17),(17,30)]:
            v,h = targets(speed,[case],start*60)[0]
            d = diagnostics(table,start,end,v,h,n<480*end)
            a = table[(table.t.shift(1)>=start)&(table.t<=end)]
            err = a.avg_tas-v if case[0]=="V" else a.avg_z-h
            sign = (1 if case[1]=="+" else -1)*(1 if start==5 else -1)
            steps.append(dict(**ident,start=start,v_ref=v,h_ref=h,**d,
                              overshoot=max(0,(sign*err).max()) if len(err) else np.nan))
    req = z["request"][:n,i]
    f = z["frequency"][1:n+1,i]
    sym = np.degrees(z["joint"][1:n+1,i,3:].mean(1))
    row.update(nose_pp_raw=np.ptp(y[:,16]),nose_pp_beat=np.ptp(table.avg_nose),
               roll_pp_beat=np.ptp(table.avg_roll),yaw_pp_beat=np.ptp(table.avg_yaw),
               y_abs=max(abs(y[:,1])),y_tail=table.avg_y.iloc[-1],
               course_abs=max(abs(table.avg_track)),yaw_abs=max(abs(table.avg_yaw)),
               roll_abs=max(abs(table.avg_roll)),track_tail=table.avg_track.iloc[-1])
    row.update(servo(z,i,n),f_min=f.min(),f_max=f.max(),df_peak=max(abs(req[:,0]-x[9])),
               freq_err=rms(f-req[:,0]),freq_peak=max(abs(f-req[:,0])),
               governor_err=max(abs(z["governed"][1:n+1,i]-req[:,0])),
               limited=z["limited"][:n,i].mean() if "limited" in z else np.nan,
               ds_peak=max(abs(np.degrees(req[:,1])-x[10])),sym_err=rms(sym-np.degrees(req[:,1])),
               dd_peak=max(abs(np.degrees(req[:,2])-x[11])))
    results.append(row)
    if case in ("mix+","V+","H+"):
        j = ["mix+","V+","H+"].index(case)
        for k,series in enumerate([table.avg_tas-speed,table.avg_z-20,table.avg_y,table.avg_f-x[9]]):
            ax[k,j].plot(table.t,series,label=mode,lw=1.45,color="#096d87" if mode=="joint" else "#c97033")


def main(root):
    out = root/"tables"
    out.mkdir()
    results,steps,probes = [],[],[]
    for speed in (8.7,9.25):
        fig,ax = plt.subplots(4,3,sharex=True,figsize=(10,7),layout="constrained")
        base = read(ROOT/f"logs/c1b2_1224/{speed}-line")
        probes.extend(pulse(read(root/f"{speed}-probe"),base,speed))
        evaluate(base,0,speed,"ff","base",results,steps,ax)
        for mode in ("ff","joint"):
            z = read(root/f"{speed}-{mode}")
            for i,case in enumerate(verify(z,speed,mode)):
                evaluate(z,i,speed,mode,case,results,steps,ax)
        for j,title in enumerate(["+0.5 m/s and +0.5 m lateral","TAS command","Height command"]):
            ax[0,j].set_title(title)
            ax[3,j].set_xlabel("Time (s)")
            for k,label in enumerate(["ΔTAS (m/s)","Δh (m)","y (m)","Δf (Hz)"]):
                a = ax[k,j]
                if not j:
                    a.set_ylabel(label)
                if k<2:
                    amp = [.25,.5][k] if j==k+1 else 0
                    a.step([0,5,17,30],[0,amp,0,0],where="post",ls="--",color="0.3",lw=1)
                a.grid(alpha=.2)
        ax[0,0].legend()
        fig.savefig(out/f"flight_{speed}.png",dpi=145)
        plt.close(fig)
    for name,rows in [("scores",results),("steps",steps),("pulse",probes)]:
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False,float_format="%.7g")


if __name__=="__main__":
    main(Path(sys.argv[1]))
