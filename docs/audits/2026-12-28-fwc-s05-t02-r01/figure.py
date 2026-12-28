from design import tables,np,pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d=pd.read_csv(tables/'daily.csv').query("group=='mixed' and rud==0 and ms==500")
m=pd.read_csv(tables/'motion.csv').query("group=='mixed' and rud==0")
s=pd.read_csv(tables/'summary.csv').query("group=='mixed' and rud==0 and ms==500 and dense==0")
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':9})
fig,ax=plt.subplots(2,2,figsize=(10,6.3),layout='constrained')
colors=['#264865','#bd532e']
for color,(version,y) in zip(colors,m.groupby('version')):
    for a,col,title in zip(ax[0],['mae_pitch','Q'],['Pitch increment MAE (deg)','Integrated q error (deg)']):
        a.plot(y.ms,y[col],marker='o',lw=2,color=color,label=version)
        a.set(xticks=y.ms,xlabel='Time after cut (ms)',title=title)
        a.grid(axis='y',alpha=.2)
ax[0,0].legend(frameon=False)
a=ax[1,0]
a.bar([f'{t[-2:]} (+{b}°)' for t,b in zip(d.day,d.b)],d.pitchA-d.pitchB,color=[colors[int(v<0)] for v in d.pitchA-d.pitchB])
a.set(title='Pitch MAE reduction at 500 ms (deg)',xlabel='September day and training choice')
a.axhline(0,color='k',lw=.6)
a=ax[1,1]
z=s.set_index('metric').loc[['parallel','climb','q','roll','yaw']]
a.bar(['Forward','Climb','q','Roll','Yaw'],-z.pct,color=[colors[int(v< -5)] for v in z.pct])
a.axhline(5,color='k',lw=.9,ls='--',label='5% limit')
a.legend(frameon=False)
a.set(title='MAE increase at 500 ms (%)',xlabel='Protection metrics')
fig.suptitle('Wt  /  NM   •   Mixed windows, six held-out development days',fontsize=14)
fig.savefig(tables/'diagnosis.png',dpi=155)
