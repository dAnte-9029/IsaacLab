"""Window attribution, beat occupancy, and plots of actual B versus held requests."""
import numpy as np
import pandas as pd
from qualify import c, D, CACHE
from replay import recent
from summarize import save, runs


def ranks():
    a = pd.read_csv(CACHE/'actions.csv')
    a = a[a.stage=='target']
    keys = ['case','window','ch']
    result = []
    for key,x in a.groupby(keys):
        x = x.set_index('branch')
        row = dict(zip(keys,key))
        for label,subset in [('main',['S','P','V10','C']),('half',['Sh','Ph','Vh','Ch'])]:
            y = x.loc[subset]
            row[label] = y.iae.idxmax() if y.iae.max()>1e-10 else '-'
            row[label+'Long'] = '+'.join(y.index[(y.longest>0)&
                np.isclose(y.longest,y.longest.max())]) or '-'
        for metric in ('iae','longest'):
            winner = x.loc[['restoreS','restoreP','restoreV','J'],metric].idxmin()
            row[metric+'Restore'] = winner if x.loc[winner,metric]<x.loc['JC',metric]-1e-10 else '-'
        result.append(row)
    save(pd.DataFrame(result),'rank')
    save(a[(a.window=='straight')&a.branch.isin(['J','JC','S','C','P','V10'])],'startup')


def load(name):
    with np.load(CACHE/(name+'.npz')) as f,np.load(CACHE/(name+'_held.npz')) as g:
        return {**dict(f),**dict(g)}


def detail():
    hits,terms = [],[]
    for name in pd.read_csv(D/'branches.csv').case.unique():
        z = load(name)
        q,edges = z['q'],z['edges']
        for k in ('J','JC','JCnative','S','P','C','V10','Ch'):
            if k in z:
                t,_,f,s,d,_ = z[k].T
                u = np.c_[f,s,d]
            else:
                t,u = q,z[k+'_u'][:,:3]
            b = z['B_u'][recent(q,t),:3]
            diff = u-b
            limits = [.045,.045,.25] if 'ramp' in name else [.0075,.025,.25]
            for col,ch in enumerate('fsd'):
                idx = (abs(diff[:,col])>=limits[col])&(t>=5)
                l,r = runs(idx,np.r_[t,len(q)/60])
                a = edges[:-1][edges[:-1]>=5]
                e = edges[1:][edges[:-1]>=5]
                duration = np.maximum(0,np.minimum(e[:,None],r)-np.maximum(a[:,None],l)).sum(1)
                hits.append(dict(case=name,branch=k,ch=ch,N=len(e),beats=sum(duration>1e-10),
                    full=sum(duration>=e-a-1e-10),maxShare=max(duration/(e-a)),events=len(l),
                    first=l[0] if len(l) else np.nan,last=r[-1] if len(r) else np.nan))
        for k in ('S','P','V10','J'):
            for col,ch in enumerate('fs'):
                x = z[k+'_terms'][300:,col]
                j = abs(x[:,3]).argmax()
                terms.append(dict(case=name,branch=k,ch=ch,t=q[300+j],V=x[j,0],w=x[j,1],
                    h=x[j,2],total=x[j,3],cancel=x[j,4],cancelIAE=sum(x[:,4])/60))
    save(pd.DataFrame(hits),'beats')
    save(pd.DataFrame(terms),'terms')


def figure(name,panels,dest):
    z = load(name)
    fig,axes = c.plt.subplots(len(panels),1,figsize=(9,2.35*len(panels)),layout='constrained')
    colors = ['#1e3547','#c34b19','#008076','#8651a5']
    for ax,(span,col,keys,difference,title) in zip(axes,panels):
        for key,color in zip(keys,colors):
            if key in z:
                t,u = z[key][:,0],z[key][:,2+col]
            else:
                t,u = z['q'],z[key+'_u'][:,col]
            base = z['B_u'][recent(z['q'],t),col] if difference else z['trim'][col]
            ax.step(t,u-base,where='post',label=key,color=color,lw=1.35)
        if difference:
            for sign in [-1,1]:
                ax.axhline(sign*[.0075,.025,.25][col],ls=':',lw=1,color='#747474')
        for edge in z['edges']:
            if span[0]<edge<span[1]:
                ax.axvline(edge,lw=.55,color='#cfd6da',zorder=0)
        ax.set_xlim(span)
        ax.set_title(title,loc='left',fontsize=11)
        ax.legend(ncol=4,fontsize=8,loc='upper right')
        ax.spines[['top','right']].set_visible(False)
        ax.margins(y=.23)
        values = [l.get_ydata()[(l.get_xdata()>=span[0])&(l.get_xdata()<=span[1])]
                  for l in ax.lines[:len(keys)]]
        lo,hi = np.min(np.concatenate(values)),np.max(np.concatenate(values))
        ax.set_ylim(lo-.13*(hi-lo),hi+.33*(hi-lo))
    axes[-1].set_xlabel('B time (s)')
    fig.suptitle(name+'   |   G requests',fontweight='bold')
    fig.savefig(D/dest,dpi=135)
    c.plt.close(fig)


if __name__=='__main__':
    ranks()
    detail()
    figure('8.7-left',[
        ((.24,.41),1,['B','P','Vh','JC'],False,'Startup   /   common correction (deg)'),
        ((4.98,5.055),2,['B','Ch','Chnative'],False,'First turn request   /   differential correction (deg)'),
        ((5.1,5.65),2,['S','C','JC','JCnative'],True,'Differential minus B (deg)')],'first.png')
    figure('9.25-left',[
        ((5.32,5.52),1,['B','J','JC'],False,'Common correction (deg)'),
        ((5.37,5.47),1,['JCmsg','JC','JCnative'],True,'Common minus B (deg)'),
        ((8.7,10.2),0,['JC','restoreV'],True,'Frequency minus B (Hz)')],'timing.png')
