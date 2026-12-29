"""Anonymous comparisons of paired differences only."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from account import *

ink,blue,red,green,gold = '#1e293b','#1565ae','#bd402d','#087f74','#b07912'
def curve(data,k):
    q,f,d,w,axes = data
    if k=='theta':
        x = (f['ang'][:,1]-d['ang'][:,1])*deg
        return x-x[0]
    if k in ('minusK','feedbackK','netK'):
        return w[k[:-1]][:,3:]@axes[:,1]
    if k=='rate':
        return q['dq']
    return deg*cumulative_trapezoid(q[k],t,initial=0)

def draw(ax,data,lines,stop):
    ax.axhline(0,color='#9ca3af',lw=.7)
    ax.axvspan(0,20,color='#f5e8ce',alpha=.58)
    for x in [100,200]:
        ax.axvline(x,color='#a8b0b8',lw=.8,ls=':')
    for name,label,color,style in lines:
        keep = t*1000 <= stop
        ax.plot(t[keep]*1000,curve(data,name)[keep],style,label=label,color=color,lw=1.7)
    ax.set_xlim(0,stop)
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='y',color='#e2e8f0',lw=.6)
    ax.tick_params(length=0,pad=5)
    ax.margins(y=.12)

def figures(data):
    plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,
                         'axes.edgecolor':'#a8b0b8','xtick.color':ink,'ytick.color':ink})
    obs = [('dq','Q',blue,'-'),('theta','Pitch',red,'-'),('net','Net external',green,'--')]
    fig,axs = plt.subplots(3,2,figsize=(10,8),sharex=True,sharey=True)
    for i,ax in enumerate(axs.flat,1):
        draw(ax,data[f'D{i}t'],obs,500)
        ax.plot(t*1000,curve(data[f'D{i}b'],'dq'),':',color=ink,lw=1.5,label='Q, Wβ')
        ax.set_title(f'D{i}',loc='left',weight='bold')
        if i%2: ax.set_ylabel('Cumulative error (°)')
        if i>4: ax.set_xlabel('Time from release (ms)')
    fig.suptitle('Six releases   /   Wt and same-window wind sensitivity',fontsize=16,y=.99)
    fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=4,loc='upper center',bbox_to_anchor=(.5,.96),frameon=False)
    fig.tight_layout(rect=(0,0,1,.93))
    fig.savefig(out/'six.png',dpi=155)
    plt.close(fig)
    fig,axs = plt.subplots(4,2,figsize=(10,9),sharex=True,sharey='row')
    parts = [('minus','Negative support',red,'-'),('feedback','Feedback',blue,'-'),('net','Net',green,'--')]
    for j,i in enumerate([1,4]):
        for ax,lines,y in zip(axs[:,j],[[(k+'K',l,c,ls) for k,l,c,ls in parts],parts,
                       [('rate','q difference',ink,'-')],obs],['Pitch impulse (N m s)','Q contributions (°)','Rate (rad/s)','Cumulative error (°)']):
            draw(ax,data[f'D{i}t'],lines,200)
            if not j: ax.set_ylabel(y)
            ax.set_xticks([0,20,50,100,150,200])
        axs[0,j].set_title(f'D{i}',loc='left',weight='bold')
        axs[-1,j].set_xlabel('Time from release (ms)')
    for i in [0,3]:
        axs[i,1].legend(frameon=False,loc='best',fontsize=8)
    fig.suptitle('Wt   /   D1 recovers rate as D4 turns down',fontsize=16)
    fig.tight_layout()
    fig.savefig(out/'timing.png',dpi=155)
    plt.close(fig)
