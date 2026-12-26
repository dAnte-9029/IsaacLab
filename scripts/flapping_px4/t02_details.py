"""Independent observation checks and segment-level comparisons."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from t02_data import TMP,OUT,read,lock,save,s,pairs
from t02_prepare import clock,interp,held
from t02_motion import Y


def trace():
    _,dev = lock()
    a,b,c,e = [98734722,101235984,102329192,104517960]
    k, = [k for k,v in dev.items() if v['flight_date']=='2026-09-13' and {a,b,c,e}<=set(read(k,'h')['h'].timestamp_us)]
    d = read(k,'p q w vert tas m s h')
    q,w,p,air = [d[n] for n in ['q','w','p','tas']]
    pt,wt,qt = map(clock,[p,w,q])
    pitch = Rotation.from_quat(q[['q[1]','q[2]','q[3]','q[0]']].values).as_euler('xyz',degrees=True)[:,1]
    nt,u,_ = s.tape(d['m'],d['s'])
    fig,axes = plt.subplots(6,1,figsize=(11,10),layout='constrained',sharex=True)
    def draw(index,t,y,name,step=False):
        keep = (t>=a)&(t<=e)
        axes[index].plot((t[keep]-a)*1e-6,y[keep],label=name,drawstyle='steps-post' if step else 'default')
    draw(0,qt,pitch,'pitch (deg)')
    draw(1,wt,w['xyz[1]'].values,'q (rad/s)')
    draw(2,air.timestamp_us.values,air.true_airspeed_m_s.values,'TAS (m/s)',True)
    draw(2,pt,np.hypot(p.vx,p.vy).values,'horizontal ground (m/s)')
    draw(3,pt,np.degrees(np.unwrap(np.arctan2(p.vy,p.vx))-np.interp(a,pt,np.unwrap(np.arctan2(p.vy,p.vx)))),'course change (deg)')
    draw(4,pt,np.interp(a,pt,p.z)-p.z.values,'height change (m)')
    for t,y,label in [(pt,p.vz.values,'-vz'),(d['vert'].timestamp_us.values,d['vert'].z_deriv.values,'-z_deriv')]:
        x = np.r_[a,t[(t>a)&(t<e)],e]
        v = interp(t,y,x)
        draw(4,x,np.r_[0,np.cumsum(-.5*(v[1:]+v[:-1])*np.diff(x)*1e-6)],label+' integral')
    for col,name in zip(pairs.coords(u).T,s.CHANNELS):
        draw(5,nt,col-held(nt,col,np.array([a]))[0],name+' change',True)
    for ax in axes:
        ax.axvspan((b-a)*1e-6,(c-a)*1e-6,color='orange',alpha=.15)
        for t in clock(d['h']):
            if a<t<e:
                ax.axvline((t-a)*1e-6,color='grey',alpha=.2)
        ax.legend(loc='upper left',ncol=4,fontsize=8)
    axes[-1].set(xlabel='Seconds since A start',xlim=(0,(e-a)*1e-6))
    fig.savefig(OUT/'continuous.png',dpi=140)


def observations():
    motion = pd.read_parquet(TMP/'motion.parquet')
    rows = []
    for (clk,h),g in motion.groupby(['clock','family']):
        if h.startswith('pair'):
            continue
        for group,sub in [('all',g),('small',g[g.labels=='small']),('diff',g[g.labels.str.contains('diff[+-]')]),
                          ('motor',g[g.labels.str.contains('motor[+-]')])]:
            if len(sub):
                mae = sub[['K_'+n for n in Y]].abs().groupby([sub.date,sub.key]).mean().groupby(level=0).mean().mean()
                rows.append(dict(clock=clk,h=h,group=group,n=len(sub),**mae.to_dict()))
    save(pd.DataFrame(rows),'continuation')
    g = motion[(motion.clock=='source')&(motion.family=='500')&motion.labels.str.contains('diff[+-]')].copy()
    g['slowed'] = abs(g.pEnd)<abs(g.pStart)
    g['crossed'] = g.pStart*g.pEnd<0
    g['direction'] = np.sign(g.diff_mean)
    save(g.groupby(['direction','slowed','crossed']).agg(n=('t','size'),p0=('pStart','mean'),p1=('pEnd','mean'),
            dp=('p','mean'),roll=('roll','mean'),dr=('r','mean')).reset_index(),'braking')
    level = pd.read_csv(OUT/'level.csv')
    z = pd.read_csv(OUT/'folds.csv').set_index('day')
    rows = []
    for r in level.itertuples():
        day = '2026-09-'+(r.block if r.block.isdigit() else '13')
        fit = z.loc[day]
        for point,hz,pitch,common,diff,rud in [(8.7,3.602483823,7.6336,-.070689191,-.037808285,-.006513089),
                                               (9.25,3.762430071,6.7498,-.062614967,-.030489359,-.016314503)]:
            rows.append(dict(section=r.block,point=point,deltaTAS=r.grid-point,deltaHz=r.hz-hz,deltaPitch=r.pitch-pitch,
                             M=r.motor,MforC1=(hz-fit.a)/fit.b,staticHz=fit.a+fit.b*r.motor,
                             C1s_rad=common,C1d_rad=diff,C1rud_rad=rud,frontAccel=r.dFront/r.dt,qRate=r.dq/r.dt))
    save(pd.DataFrame(rows),'comparison')




def climb_groups():
    x = pd.read_parquet(TMP/'motion.parquet')
    g = x[(x.clock=='source') & (x.family=='1000') & x.labels.str.contains('motor[+-]')].copy()
    past = np.load(TMP/'design.npz')['past'][g.index]
    g['priorClimb'] = -past[:,past.shape[1]//4+2]
    rows = []
    for up,a in g.groupby(g.priorClimb>0):
        for y in ['q','pitch','front','tas','climb','height']:
            b = a.dropna(subset=['U_'+y])
            day = b[['H_'+y,'U_'+y]].abs().groupby([b.date,b.key]).mean().groupby(level=0).mean()
            for date,r in day.iterrows():
                rows.append(dict(up=up,y=y,day=date,n=(b.date==date).sum(),history=r.iloc[0],real=r.iloc[1],
                                 gain=r.iloc[0]-r.iloc[1]))
    save(pd.DataFrame(rows),'prior_climb')


if __name__=='__main__':
    trace()
    observations()
    climb_groups()
