import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from measure import out,pd,np

s=pd.read_pickle(out/'summary').query("group=='mixed' and dense==0")
d=pd.read_pickle(out/'paired').query("dense==0 and metric=='yaw'")
c=pd.read_pickle(out/'commands').query("group=='mixed' and wind=='Wbeta' and dense==0 and ms==500 and metric=='yaw'")
fig,axes=plt.subplots(1,3,figsize=(12,3.9),layout='constrained')
colors=['#657489','#007974','#c65b2c']
for ax in axes:
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.18)
    ax.set_axisbelow(True)
for w,label,color in zip(['Wt','Wbeta','Wmirror'],['Wt','Wβ','Mirror'],colors):
    axes[0].plot(d.day.str[-2:],d[w],'o-',color=color,label=label)
    a=s[s.metric=='pitch']
    axes[1].plot(a.ms,a['bias'+w],'o-',color=color)
    a=s[s.metric=='Q']
    axes[1].plot(a.ms,a['bias'+w],':',color=color,lw=2)
axes[0].legend(frameon=False,ncols=3,fontsize=8,loc='upper left')
axes[0].set(ylim=(0,61),xlabel='September day',ylabel='MAE (deg)')
axes[1].set(xticks=[100,200,500],xlabel='Time (ms)',ylabel='Bias (deg)',ylim=(-15,0))
axes[1].text(.02,.04,'Solid: pitch     Dotted: ∫q',transform=axes[1].transAxes,fontsize=9)
for rud,delta,col in [(-10,-.11,'#007974'),(10,.11,'#61519a')]:
    a=c[c.rud==rud].set_index('pair').loc[['0M','M4','04']]
    axes[2].errorbar(np.arange(3)+delta,a.gain,yerr=[a.gain-a.low,a.high-a.gain],
                     fmt='o',color=col,capsize=4,label=f'{rud:+d}')
axes[2].axhline(0,color='#444',lw=.9)
axes[2].set(xticks=range(3),xticklabels=['0 → M','M → 4','0 → 4'],ylabel='MAE reduction (deg)',xlabel='Command update')
axes[2].legend(frameon=False,ncols=2,fontsize=9)
for ax,title in zip(axes,['NM  /  Heading at 500 ms','NM  /  Pitch drift','Wβ  /  Heading gain, 95% CI']):
    ax.set_title(title,loc='left',fontsize=12,fontweight='bold',pad=12)
fig.savefig(out/'mixed.png',dpi=150)
