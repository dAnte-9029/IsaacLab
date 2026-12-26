"""Post-score display only, using the anonymous T05 CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path('docs/audits/2026-12-26-t05')
drive = pd.read_csv(out/'drive_units.csv')
motion = pd.read_csv(out/'motion.csv')
fig,axes = plt.subplots(1,3,figsize=(12,5.4),layout='constrained',width_ratios=[1,1,1.55])
for ax,y,title in zip(axes,['terminal','turn'],['Terminal frequency (Hz)','Relative turns']):
    g = drive[drive.y.eq(y)]
    ix = np.arange(len(g))
    ax.axhspan(-.5,2.5,color='#eef4fb')
    for name,marker,color in [('D0','x','#77889b'),('D1H','^','#cc691c'),('D1U','o','#006e71')]:
        ax.scatter(g[name],ix,label=name,marker=marker,color=color,s=32)
    ax.set_yticks(ix,[f'{u}  ({n})' for u,n in zip(g.unit,g.n)])
    ax.set_ylim(len(g)-.5,-.5)
    ax.set_xlim(left=0)
    ax.grid(axis='x',alpha=.2)
    ax.set_title(title)
    ax.set_xlabel('MAE   |   flight (windows)')
axes[0].legend(loc='lower center',bbox_to_anchor=(.5,-.27),ncol=3,fontsize=8)
rows = []
for (h,label),g in motion.query("clock=='source' and group in ['diff','motor']").groupby(['h','group']):
    for y,v in g.groupby('y',sort=False):
        assert len(v)==2
        passing = (v.vsH>0)&(v.vsZ>0)
        rows.append(dict(ms=h,event=label,output=y,
                         verdict=['明确失配','有限支持','通过'][passing.sum()],
                         **{str(r.date[-2:])+k:getattr(r,k) for r in v.itertuples()
                            for k in ['n','units','U','vsH','vsZ']}))
table = pd.DataFrame(rows)
ax = axes[2]
xs = table[['27vsH','27vsZ','29vsH','29vsZ']].values
ax.imshow(np.sign(xs),cmap=matplotlib.colors.ListedColormap(['#f8d3bf','#d2eee8']),aspect='auto')
for (i,j),val in np.ndenumerate(xs):
    ax.text(j,i,f'{val:+.3f}',ha='center',va='center',fontsize=9)
ax.set_xticks(range(4),['27 / H','27 / Z','29 / H','29 / Z'])
ax.set_yticks(range(len(rows)),table.output)
ax.axhline(5.5,color='white',lw=3)
ax.axvline(1.5,color='white',lw=3)
ax.set_title('Motion  |  control MAE minus U')
ax.set_xlabel('Top: differential 0.5 s   /   Bottom: motor 1 s')
fig.suptitle('T05    |    1 s motor drive by flight                         Motion gains in native units',fontsize=14)
if __name__=='__main__':
    table.to_csv(out/'evidence.csv',index=False,mode='x',float_format='%.7g')
    with (out/'results.png').open('xb') as f:
        fig.savefig(f,format='png',dpi=135)
