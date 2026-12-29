"""Paired window diagnostics, using the published lightweight tables only."""
from summary import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
z=index('comparison')
fig,axes=plt.subplots(2,2,figsize=(12,7.4),layout='constrained')
blue,orange,gray='#166a82','#ca552d','#344459'
x=np.arange(6)
for ax in axes.ravel():
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e0e8eb')
    ax.axhline(0,color=gray,lw=.8)
    ax.set_xticks(x,[f'D{i}' for i in range(1,7)])
def bars(ax,title,y1,y2,a,b):
    ax.set_title(title,loc='left',weight='bold')
    for i,y,c,label in [(-1,y1,blue,a),(1,y2,orange,b)]:
        ax.bar(x+i*.18,y,.35,color=c,label=label)
    ax.legend(frameon=False,ncol=2,loc='upper right')
    ax.margins(y=.2)
def series(span,field,wind='Wt'):
    return z.xs((wind,span),level=['wind','span'])[field].values
bars(axes[0,0],'A   200 ms 角冲量映射到 Q（°）',series('main','minus'),series('main','feedback'),'负支撑','自由反馈')
bars(axes[0,1],'B   100–200 ms 主翼对 Q 的贡献（°）',series('mid','wingprior'),series('mid','wingnew'),'前段遗留','当段新增')
bars(axes[1,0],'C   100–200 ms 主翼抬头角冲量（N·m·s）',series('mid','wingFK'),series('mid','wingRK'),'自由 F','规定 R')
bars(axes[1,1],'D   200 ms 俯仰增量差（°）',series('main','theta'),series('main','theta','Wbeta'),'Wt','Wβ')
axes[1,1].set_ylim(-12,2.5)
fig.suptitle('六个开发窗  |  A–C 为 Wt，D 为同键风敏感性  ·  480 Hz 条件核算',fontsize=15)
fig.savefig(root/'timing.png',dpi=155)
