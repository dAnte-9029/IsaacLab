"""Offline C1C. Times are physical seconds, complete phase cycles only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from c1a_math import command, sections
from c1a_analyze import LIM, NAMES
from c1b_analyze import cycles, state, score, EVENTS, plt
from c1b2_analyze import recovery, COLS
from c1b3 import Joint
from c1b3_analyze import valid, settle, read
from c1c import CASES, Guidance, setup, cross, reference, wrap


def censor(flags, maneuver):
    use = flags.copy()
    if maneuver:
        for key in ("cross_track", "height"):
            use[2400:, EVENTS.index(key)] = False
    return valid(use)


def bands(a, speed, turning):
    h = abs(a.eh) <= (1 if turning else .5)
    if turning:
        gate = h & (abs(a.psi)<=5) & (abs(a.roll)<=5)
    else:
        gate = h & (abs(a.vz)<=.2)
    tas = abs(a.tas-speed)<=.1*speed
    line = (abs(a.cross)<=.10) & (abs(a.psi)<=.5) & (abs(a.chi)<=.2)
    strict = gate & tas & line & (abs(a.rate)<=.3) & (abs(a.vz)<=.10)
    return gate, tas, line, strict


def timing(a, mask):
    good = a.t[mask]
    last = np.flatnonzero(~np.asarray(mask))
    j = last[-1]+1 if len(last) else 0
    return (good.iloc[0]-5 if len(good) else np.nan,
            a.t.iloc[j]-5 if j<len(a) else np.nan)


def assess(a, speed, turning, safe):
    gate, tas, line, strict = bands(a, speed, turning)
    tail = a.start>=17
    ok = lambda b: bool(tail.any() and b[tail].all())
    required = gate & tas
    if not turning:
        required &= line
    first, sustained = timing(a, required)
    return dict(gate=ok(gate), tas_ok=ok(tas), line=ok(line), strict=safe and ok(strict),
                passed=safe and ok(required), first=first, sustained=sustained if safe else np.nan,
                strict_since=timing(a, strict)[1] if safe else np.nan)


def verify(z, speed, mode):
    rows = setup(speed, mode)
    steps = 1800 if mode=="base" else 1200
    assert z["flags"].shape == (steps*8,len(rows),len(EVENTS))
    for k, goal in [("position", np.tile([0,0,20],(len(rows),1))),
                    ("velocity", rows[:,:3]), ("omega", rows[:,6:9]),
                    ("euler", np.radians(rows[:,3:6])), ("phase", 0)]:
        np.testing.assert_allclose(z[k][0],goal,atol=3e-6,rtol=0)
    assert not z["wind"].any()
    steps = min(censor(f,mode!="base")[0] for f in z["flags"].transpose(1,0,2))//8
    np.testing.assert_allclose(z["t"][:steps*8+1,0],np.arange(steps*8+1)/480,atol=1e-8)
    law = Guidance(speed, command(rows).astype("f"))
    baseline = Joint(speed, law.trim)
    keys = "phase euler omega velocity position".split()
    for n in range(steps):
        samples = [{k:z[k][j] for k in keys} for j in range(max(0,n*8-7),n*8+1)]
        u, raw = law.control(samples,mode,n)
        if mode != "open" and (n<300 or len(rows)==1):
            height = reference(speed,mode,n)[2]
            b3 = baseline.step(samples,np.tile([speed,height],(len(rows),1)))
            np.testing.assert_array_equal(b3.astype("f"),u.astype("f"))
        np.testing.assert_array_equal(u.astype("f"), z["request"][8*n])
        np.testing.assert_allclose(raw,z["raw"][n],atol=1e-10)
    req = z["request"][:8*steps]
    np.testing.assert_array_equal(req,req[::8].repeat(8,0))
    np.testing.assert_allclose(req[:,:,3],command(rows[0])[3],atol=1e-7)
    np.testing.assert_allclose(z["target"][:8*steps,:,2:].mean(2),req[:,:,1],atol=1e-6)
    np.testing.assert_allclose(np.diff(z["target"][:8*steps,:,2:],axis=2)[:,:,0],-2*req[:,:,2],atol=1e-6)


def actuators(z,i,n,y,trim):
    raw = z["raw"][:,i].repeat(8,axis=0)[:n]
    target = z["target"][:n,i]
    req = z["request"][:n,i]
    f, s, d, r = trim[9:]
    df, ds, dd, line, bank = raw.T
    row = dict(clip=z["clipped"][:n,i].any(1).mean(), limited=z["limited"][:n,i].mean(),
               bank_cap=(abs(line-bank)>1e-8).mean(), bank_peak=max(abs(bank)),
               f_sat=(abs(df)>=.4).mean(), s_sat=(abs(ds)>=2).mean(),
               df=max(abs(df)), ds=max(abs(ds)), dd=max(abs(dd)),
               f_lag=max(abs(y[1:,26]-req[:,0])))
    row["mix_room"] = LIM-np.degrees(abs(req[:,1])+abs(req[:,2])).max()
    for j,k in enumerate(("f","rud","left","right")):
        v = (f+df,np.full(n,r),s+ds+d+dd,s+ds-d-dd)[j]
        cmd = target[:,j] if not j else np.degrees(target[:,j])
        actual = y[:,NAMES.index(k)]
        for label,x in [("raw",v),("cmd",cmd),("actual",actual)]:
            row[k+"_"+label+"_min"] = x.min()
            row[k+"_"+label+"_max"] = x.max()
        if j:
            rate = abs(y[:,NAMES.index("d"+k)])
            row[k+"_speed"] = np.degrees(rate.max())
            row[k+"_at_urdf_rate"] = (rate[1:]>=10-1e-5).mean()
            row[k+"_margin"] = LIM-max(abs(actual))
            row[k+"_near"] = (LIM-abs(actual[:-1])<=.5).mean()
    governor = y[:,NAMES.index("governor")]
    row.update(gov_min=governor.min(),gov_max=governor.max(),
               gov_slew=max(abs(np.diff(governor[::8])))*60)
    return row


def straight(table,y,speed,flags):
    row = {}
    for end in [10,30]:
        m,reason = valid(flags[:480*end])
        a = table[table.t<=m/480]
        good = reason=="none" and len(a)>=6
        s = score(a,y[:m+1],speed,None if good else m+1) if len(a)>=6 else {}
        s.pop("closure",None)
        s["passed"] = good and s["hold"] and s["safety"]
        s["line"] = recovery(a.t.to_numpy(),a[COLS].to_numpy()) if good else np.nan
        s["long"] = settle(a.t.to_numpy(),np.c_[a.avg_tas-speed,a.avg_z-20,a.avg_vz]) if good else np.nan
        row.update({k+str(end):v for k,v in s.items()})
    return row


def evaluate(z, speed, mode, i, output):
    case = CASES[mode][i]
    ident = dict(speed=speed,case=case)
    flags = z["flags"][:,i]
    n,event = censor(flags,mode!="base")
    row = dict(**ident,event=event,valid=n/480,passed=False)
    for key in ("height","cross_track"):
        hits = np.flatnonzero(flags[:n,EVENTS.index(key)])
        row["old_"+key] = (hits[0]+1)/480 if len(hits) else np.nan
    if n<2:
        return row
    y = state({k:v[:n+1] for k,v in z.items()},i)
    edges = sections(z["phase"][:n+1,i])
    act = actuators(z,i,n,y,setup(speed,mode)[i])
    output["actuators"].append(dict(**ident,**act))
    row["raw_roll"] = max(abs(y[:,6]))
    safe = event=="none" and row["raw_roll"]<=35 and max(act[k+"_near"] for k in ("rud","left","right"))<=.05
    row["safe"] = safe
    if len(edges)<2:
        return row
    a = cycles(y,edges)
    if mode=="base":
        straight_row = straight(a,y,speed,flags)
        output["straight"].append(dict(**ident,**straight_row))
        row["passed"] = all(straight_row["passed"+s] and np.isfinite(straight_row["line"+s])
                            and np.isfinite(straight_row["long"+s]) for s in ("10","30"))
    a["start"] = edges[:-1]/480
    a["rate"] = a.dyaw/(a.t-a.start)
    a = a.rename(columns=lambda k:k.removeprefix("avg_"))
    fields = "start t x y z tas vz nose roll yaw track beta rate f rud left right".split()
    a = a[fields].copy()
    if n>=2400:
        pre = a[a.t<=5].iloc[-1]
        output["switch"].append(dict(**ident,**dict(zip(NAMES,y[2400])),
                                     **{"beat_"+k:pre[k] for k in fields}))
    angle,goal,_,_ = reference(speed,mode,300)
    angle = angle[i]
    a["cross"] = cross(a.x,a.y,angle,speed)
    for k,col in [("psi",a.yaw),("chi",a.track)]:
        a[k] = np.degrees(wrap(np.radians(col)-angle))
    a["eh"] = a.z-goal
    a["goal"] = goal
    a["heading"] = np.degrees(angle)
    ticks = np.floor(a.t*60).astype(int)
    a["href"] = [reference(speed,mode,j)[2] for j in ticks]
    ticks = np.minimum(ticks,len(z["raw"])-1)
    a["bank"] = z["raw"][ticks,i,4]
    a["f_raw"] = setup(speed,mode)[i,9]+z["raw"][ticks,i,0]
    a["f_cmd"] = z["target"][8*ticks,i,0]
    a["governed"] = z["governed"][np.floor(a.t*480).astype(int),i]
    a["left_cmd"], a["right_cmd"] = np.degrees(z["target"][8*ticks,i,2:]).T
    a = a[a.start>=(0 if mode=="base" else 5)]
    output["beats"].extend(a.assign(**ident).to_dict("records"))
    if a.empty:
        return row
    if mode!="base":
        row.update(assess(a,speed,angle!=0,safe))
    tail = a[a.start>=(27 if mode=="base" else 17)]
    row.update(count=len(tail),end=a.t.iloc[-1],loss=max(0,speed-a.tas.min()),
               drop=max(0,20-a.z.min()),over=max(0,(np.sign(angle)*a.psi if angle else a.eh).max()),
               up=a.vz.max(),down=a.vz.min(),roll=a.roll.abs().max(),beta=a.beta.abs().max(),
               raw_beta=max(abs(y[:,18])),raw_loss=speed-min(y[:,15]),raw_drop=20-min(y[:,2]),
               raw_up=max(y[:,5]),raw_down=min(y[:,5]),cross_all=a.cross.abs().max())
    if angle:
        reach = a.t[np.sign(angle)*a.roll<=-2]
        row["bank2"] = reach.iloc[0]-5 if len(reach) else np.nan
    for k in "eh tas vz psi chi track roll beta rate cross".split():
        row[k+"_mean"] = tail[k].mean()
        row[k+"_peak"] = tail[k].abs().max()
        if len(tail)>1:
            row[k+"_trend"] = np.polyfit(tail.t,tail[k],1)[0]
    row["ev_peak"] = (tail.tas-speed).abs().max()
    return row


def analyze(root, jobs):
    output = {k:[] for k in ("scores","beats","actuators","straight","switch")}
    for job in jobs:
        v,mode = job.split("-")
        z = read(root/job)
        verify(z,float(v),mode)
        for i in range(len(CASES[mode])):
            output["scores"].append(evaluate(z,float(v),mode,i,output))
    return {k:pd.DataFrame(v) for k,v in output.items()}


def plot(a, speed, dest):
    panels = [("y","Ground track (m)"),("cross","Line offset (m)"),("z","Height (m)"),
              ("tas","TAS (m/s)"),("yaw","Heading (deg)"),("roll","Roll (deg)"),
              ("nose","Nose up (deg)"),("beta","Sideslip (deg)"),("f","Frequency (Hz)"),
              ("vz","Vertical speed (m/s)"),("left","Left (deg)"),("right","Right (deg)")]
    fig, axes = plt.subplots(6,2,figsize=(10,12),layout="constrained")
    colors = dict(step="#a64b07",ramp="#128465",left="#125cad",right="#b42b73",
                  left8="#48218b",right8="#99550a",left3="#6497c5",right3="#da91b6",base="#555555")
    for ax,(key,title) in zip(axes.flat,panels):
        if key=="y":
            x = np.array([5,20])*speed
            for sign in [-1,1]:
                ax.plot(x,(x-7.6*speed)*sign*np.tan(np.pi/6),":",color="gray")
            ax.set_aspect("equal",adjustable="datalim")
            ax.set_xlabel("X (m)")
        else:
            ax.axvspan(12,15,color="#edf2f4")
            ax.set_xlim(0,15)
        for case,b in a.groupby("case"):
            b = b[(b.start>=5)&(b.t<=20)]
            color = colors[case]
            ax.plot(b.x if key=="y" else b.t-5,b[key],label=case,color=color,
                    ls="--" if case.endswith("3") else ("-." if case.endswith("8") else "-"),lw=1.25)
            if key=="z" and case=="ramp":
                ax.plot(b.t-5,b.href,":",color=color)
        if key=="yaw":
            for goal in [-30,30]:
                ax.axhline(goal,color="gray",ls=":",lw=1)
        ax.set_ylabel(title)
        ax.grid(alpha=.2)
    axes[0,0].legend(ncol=1,fontsize=7,loc="center left")
    fig.suptitle(f"C1C   /   {speed:.2f} m/s     •     Beat means vs seconds from command")
    fig.savefig(dest/f"flight_{speed}.png",dpi=125)
    plt.close(fig)


def actuator_plot(root, dest):
    """Plot the actual 480 Hz lag; beat averages would hide the roll transient."""
    fig, axes = plt.subplots(2,3,figsize=(11,5),layout="constrained")
    for speed, panels in zip((8.7,9.25),axes):
        for ax,mode in zip(panels,("step","ramp","final")):
            z = read(root/f"{speed}-{mode}")
            stop = censor(z["flags"][:,0],True)[0]
            end = min(stop,480*(7 if mode=="final" else 13))
            if end<=2400:
                continue
            sl = slice(2400,end)
            t = np.arange(end-2400)/480
            if mode=="final":
                for j,color,name in [(2,"#125cad","L"),(3,"#b42b73","R")]:
                    ax.step(t,np.degrees(z["target"][sl,0,j]),where="post",
                            color=color,ls=":",label=name+" cmd")
                    ax.plot(t,np.degrees(z["joint"][sl,0,j+1]),color=color,label=name+" actual")
                ax.set_title("Left turn / tail (deg)")
            else:
                f = setup(speed,mode)[0,9]
                ax.plot(t,f+z["raw"][:,0,0].repeat(8)[sl],color="#d56b18",label="Raw")
                ax.plot(t,z["target"][sl,0,0],color="#452078",label="Cmd",lw=2,ls="--")
                ax.plot(t,z["governed"][sl,0],color="#149478",label="Governor",ls=":")
                ax.plot(t,z["frequency"][sl,0],color="#1d3443",label="Actual",lw=1)
                ax.set_title(mode.capitalize()+" / frequency (Hz)")
            ax.grid(alpha=.2)
            ax.legend(fontsize=7,ncol=2)
            ax.set_xlabel("Seconds from command")
        panels[0].set_ylabel(f"{speed:.2f} m/s")
    fig.savefig(dest/"actuation.png",dpi=125)
    plt.close(fig)


if __name__=="__main__":
    root = Path(sys.argv[1])
    jobs = ["8.7-small","8.7-turn"]+[f"{v}-{m}" for v in (8.7,9.25) for m in ("base","step","ramp","final")]
    tables = analyze(root,jobs)
    dest = root/"tables"
    dest.mkdir(exist_ok=True)
    for name,frame in tables.items():
        frame.to_csv(dest/(name+".csv"),index=False,float_format="%.7g")
    for speed,a in tables["beats"].groupby("speed"):
        plot(a,speed,dest)
    actuator_plot(root,dest)
