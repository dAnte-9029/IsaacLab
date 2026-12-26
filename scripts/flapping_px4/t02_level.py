"""C0 sections, with independent native and resampled TAS integration."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from t02_data import OUT,save,read,lock,s,pairs
from t02_prepare import clock,interp,held


def segment(k,lo,hi,block):
    d = read(k,'h p w q tas m s vert')
    p,w,q,air = [d[z] for z in ['p','w','q','tas']]
    h = clock(d['h'])
    marks = h[(h>=lo)&(h<=hi)]
    assert marks[0]==lo and marks[-1]==hi
    pt,wt,qt = map(clock,[p,w,q])
    at = air.timestamp_us.values
    tas = air.true_airspeed_m_s.values
    nt,u,_ = s.tape(d['m'],d['s'])
    angles = np.unwrap(Rotation.from_quat(q[['q[1]','q[2]','q[3]','q[0]']].values).as_euler('xyz'),axis=0)
    rows = []
    for n,(a,b) in enumerate(zip(marks,marks[1:])):
        def inside(ts):
            return ts[(ts>=a)&(ts<b)]
        def mean(ts,y,step=False):
            t = np.unique(np.r_[a,inside(ts),b])
            if step:
                return np.diff(t)@held(ts,y,t[:-1])/(b-a)
            return np.trapz(interp(ts,y,t),t)/(b-a)
        def change(ts,y):
            return np.diff(interp(ts,y,np.array([a,b])))[0]
        sel = inside(at)
        assert len(sel)
        t = np.linspace(a,b,101)
        v = np.array([interp(pt,p[col].values,t) for col in ['vx','vy','vz']]).T
        rot = Rotation.from_euler('xyz',np.array([interp(qt,y,t) for y in angles.T]).T)
        front = rot.inv().apply(v)[:,0]
        ground = np.linalg.norm(v[:,:2],axis=1)
        grid = inside(p.timestamp_us.values)
        src = held(at,air.airspeed_source.values,np.r_[a,sel])
        row = dict(block=block,beat=n+1,dt=(b-a)*1e-6,hz=1e6/(b-a),samples=len(sel),
                   first_ms=(sel[0]-a)/1000,source=src[0],switches=np.count_nonzero(np.diff(src)),
                   tas=mean(at,tas,True),linear=mean(at,tas),grid=held(at,tas,grid).mean(),
                   raw=held(at,tas,sel).mean(),ground=np.trapz(ground)/100,front=np.trapz(front)/100,
                   dFront=np.diff(front[[0,-1]])[0],dGround=ground[-1]-ground[0],
                   pitch=np.degrees(mean(qt,angles[:,1])),dPitch=np.degrees(change(qt,angles[:,1])),
                   q=mean(wt,w['xyz[1]'].values),dq=change(wt,w['xyz[1]'].values),
                   dCourse=np.degrees(change(pt,np.unwrap(np.arctan2(p.vy,p.vx)))),
                   climb=-mean(pt,p.vz.values),dh=-change(pt,p.z.values),
                   deriv=-mean(d['vert'].timestamp_us.values,d['vert'].z_deriv.values)*(b-a)*1e-6)
        row['vzInt'] = row['climb']*row['dt']
        row.update(zip(['motor','common','diff','rudder'],mean(nt,pairs.coords(u),True)))
        rows.append(row)
    return rows


if __name__=='__main__':
    _,dev = lock()
    levels = pd.read_csv('docs/audits/2026-12-24-t01/level.csv')
    rows = []
    for block,r in zip(['12','A','B','28'],levels.itertuples()):
        keys = [k for k,info in dev.items() if info['flight_date']==r.date and
                {r.start_us,r.end_us}<=set(read(k,'h')['h'].timestamp_us)]
        assert len(keys)==1
        rows.extend(segment(keys[0],r.start_us,r.end_us,block))
        if block=='A':
            rows.extend(segment(keys[0],101235984,102329192,'middle'))
    df = pd.DataFrame(rows)
    save(df,'beats')
    sums = 'dt dFront dGround dPitch dq dCourse dh deriv vzInt samples switches'.split()
    level = df.groupby('block').agg({n:'sum' if n in sums else 'mean' for n in df.columns[2:]})
    for speed,f,angle in [(8.70,3.602483823,7.6336),(9.25,3.762430071,6.7498)]:
        level['dTas'+str(speed)] = level.grid-speed
        level['dHz'+str(speed)] = level.hz-f
        level['dTheta'+str(speed)] = level.pitch-angle
    save(level.reset_index(),'level')
    bridge = df[df.block.isin(['A','middle','B'])].copy()
    assert len(bridge)==21
    t = bridge.dt.cumsum().values
    fig,axes = plt.subplots(6,1,figsize=(10,10),sharex=True,layout='constrained')
    for ax,cols,y in zip(axes,[['tas','grid','linear','ground'],['pitch'],['dq','dCourse'],['motor','common','diff','rudder'],['dh','vzInt','deriv'],['samples']],
                         ['m/s','deg','rad/s, deg','command','cumulative m','TAS n']):
        for col in cols:
            data = bridge[col].values
            ax.step(np.r_[0,t],np.r_[data[0],data],where='pre',label=col) if col!='dh' and y!='cumulative m' else ax.plot(np.r_[0,t],np.r_[0,data.cumsum()],label=col)
        ax.axvspan(t[8],t[12],color='#dc911d',alpha=.15)
        ax.legend(loc='upper left',ncol=4,fontsize=8)
        ax.set_ylabel(y)
        ax.grid(alpha=.2)
    axes[-1].set_xlabel('Seconds since A start | Hall sections')
    fig.savefig(OUT/'bridge.png',dpi=145)
