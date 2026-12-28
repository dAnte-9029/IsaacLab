"""Rebuild the summary from lightweight tables alone."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

D = Path(__file__).resolve().parent
beats = pd.read_csv(D/'beats.csv')
pairs = pd.read_csv(D/'pairs.csv')
colors = {'B':'#17243a','Q':'#007f78','E+':'#b65314','E-':'#6466ae','S0':'#a92442'}
fig,axs = plt.subplots(2,2,figsize=(10,6),layout='constrained')
for ax,(v,case) in zip(axs[0],[(8.7,'right'),(9.25,'left')]):
    sample = beats[(beats.speed==v)&(beats.case==case)]
    for name,color in colors.items():
        a = sample[sample.branch==name]
        ax.plot(a.end-5,a.z-20,color=color,label=name,lw=1.5)
    ax.axhline(-1,ls=':',color='#606975')
    ax.set_title(f'{v:.2f} m/s  ·  {case} turn',loc='left')
    ax.set(xlabel='Time after switch (s)',ylabel='Beat height − 20 m (m)')
axs[0,0].legend(ncol=5,fontsize=8,frameon=False,loc='lower left')
for ax,metric,label,limit in zip(axs[1],['height_metric','loss'],
                                ['Change in drop or overshoot (m)','Change in speed loss (m/s)'],[.1,.04]):
    for i,name in enumerate(['Q','E+','E-']):
        a = pairs[pairs.branch==name]
        x = np.where(a.speed==8.7,0,3)+a.case.map({'left':0,'right':1,'ramp':2})
        ax.bar(x+(i-1)*.23,a[metric],width=.22,color=colors[name])
    ax.set_xticks(range(6),['8.70 L','8.70 R','8.70 up','9.25 L','9.25 R','9.25 up'])
    ax.set_title(label,loc='left')
    ax.axhline(0,color='#17243a',lw=.7)
    for sign in (-1,1):
        ax.axhline(sign*limit,color='#a92442',ls='--',lw=1)
    ax.set_ylim(-1.12*limit,1.12*limit)
for ax in axs.flat:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.15)
    ax.tick_params(labelsize=8)
fig.savefig(D/'effects.png',dpi=150)

fig,axs = plt.subplots(2,2,figsize=(9,5),layout='constrained',sharex=True,sharey='row')
for col,case in enumerate(['left','right']):
    for name in ['B','E+','E-']:
        a = beats[(beats.speed==9.25)&(beats.case==case)&(beats.branch==name)]
        for ax,k,scale in [(axs[0,col],'cross',1000),(axs[1,col],'yaw_rate',1)]:
            ax.plot(a.end-5,scale*abs(a[k]),'.-',color=colors[name],label=name)
    axs[0,col].set_title('9.25 m/s  ·  '+case+' turn',loc='left')
    axs[1,col].set_xlabel('Time after switch (s)')
for ax in axs.flat:
    ax.set_xlim(7.55,9.55)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.15)
for ax in axs[0]:
    ax.axhline(100,color='#a92442',ls='--')
    ax.set_ylim(80,115)
for ax in axs[1]:
    ax.axhline(.3,color='#a92442',ls='--')
    ax.set_ylim(0,.38)
axs[0,0].set_ylabel('|Cross-track| (mm)')
axs[1,0].set_ylabel('|Yaw rate| (deg/s)')
axs[1,0].legend(frameon=False,ncol=3,loc='lower left')
fig.savefig(D/'recovery.png',dpi=140)
