from stats import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

a=load('curve',['pilot','eval'])
a=a[a.ok & (a.group=='mixed')]
y=['pitch','parallel','q','climb','hz','turn']
fig,axes=plt.subplots(3,2,figsize=(10,8),sharex=True,layout='constrained')
colors=['#153750','#c26d10','#14795c']
for j,rud in enumerate([-10,10]):
    x=a[(a.wind=='Wt')&(a.rud==rud)].copy()
    x[primary]=x[primary].abs()
    t=mean(x,['step','branch'],primary).reset_index()
    for ax,c,unit in zip(axes[:,j],primary,['Pitch (deg)','Forward (m/s)','q (rad/s)']):
        for color,(br,b) in zip(colors,t.groupby('branch',sort=False)):
            ax.plot(b.step/480,b[c],label='G'+br,color=color,lw=1.6)
        ax.grid(alpha=.18)
        ax.set_ylabel(unit)
        ax.set_xlim(0,.5)
        ax.set_ylim(bottom=0)
    axes[0,j].set_title(f'Rudder {rud:+} deg/unit')
    axes[0,j].legend(frameon=False)
    axes[-1,j].set_xlabel('Time from cut (s)')
fig.suptitle('Mixed windows | Wt | Hall event-time assumption\nMean absolute increment error, equal flight and day weights')
fig.savefig(OUT/'mixed.png',dpi=150)
a=a[a.step%8==0].copy()
a[['mae_'+c for c in y]]=a[y].abs()
save(mean(a,['wind','tag','branch','rud','step'],y+['mae_'+c for c in y]).reset_index(),'curves')
beats=load('beat',['pilot','eval'])
beats=beats[beats.group=='mixed'].copy()
fields=[]
for c in ['q','pitch','climb','parallel']:
    angle=np.radians(beats[c+'Angle'])
    beats[c+'Sin']=np.sin(angle)
    beats[c+'Cos']=np.cos(angle)
    fields.extend([c+v for v in ['Mean','Amp','Observed','Sin','Cos']])
by=['wind','tag','branch','rud','beat']
d=mean(beats,by,fields+['qPhaseRMSE','climbPhaseRMSE'])
for c in ['q','pitch','climb','parallel']:
    d[c+'deg']=np.degrees(np.arctan2(d[c+'Sin'],d[c+'Cos']))
save(d.join(beats.groupby(by).agg(windows=('i','size'),days=('day','nunique'),flights=('key','nunique'))).reset_index(),'beats')
cuts=load('cuts',['pilot','eval'])
cuts=cuts[(cuts.step<=2)&cuts.group.eq('mixed')]
save(mean(cuts,['wind','tag','branch','rud','step'],['pitch','parallel','q','alpha','governed']+
          [c+str(i) for c,n in [('total',6),('tail',6),('joint',5),('joint_velocity',5),('constraint',2),('actual',3)] for i in range(n)]).reset_index(),'first_steps')
