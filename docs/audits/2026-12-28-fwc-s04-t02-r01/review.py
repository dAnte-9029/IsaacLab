"""Focused integrity checks, screen and paired figures, after analysis."""
from online import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json


def table(name):
    return pd.read_csv(D/(name+'.csv'))


def check():
    ledger = table('ledger')
    assert len(ledger)==24 and sum(ledger.branch=='B')==8
    assert not ledger.duplicated(['slot','branch']).any()
    assert ledger[ledger.branch!='B'].branch.value_counts().to_dict()==dict(JCnative=8,JC50=4,V10=2,J=2)
    assert len(table('integrity'))==16
    pre = table('pre')
    assert len(pre)==48 and not pre.changed.any()
    assert len(table('decomp'))==48 and table('decomp').residual.max()<1e-11
    assert len(table('recovery'))==40
    assert len(table('straight'))==4
    force = {}
    for job in GROUPS:
        data = json.loads((ROOT/job/'force.json').read_text())
        assert data['version']=='G' and data['source']=='actual_joint_position'
        for k in ['rudder_rad','left_elevon_rad','right_elevon_rad']:
            assert data[k][2]==data[k][3]
        force[job] = data
    (D/'force.json').write_text(json.dumps(force,indent=1)+'\n')
    cost = table('cost').set_index(['slot','branch','end','layer','ch'])
    for entry in pd.read_csv(r.D/'executed.csv').itertuples():
        if 'base' not in entry.case:
            for k,label in [('actual','actualTV'),('recv','requestTV')]:
                np.testing.assert_allclose(cost.loc[(entry.case,'B',20,k,entry.ch),'tv'],
                                           getattr(entry,label),rtol=1e-6)
    rows = []
    for v in (8.7,9.25):
        for side in ('left','right'):
            slot = f'{v}-{side}'
            for ch in ('f','s'):
                def get(b,layer='actual'):
                    return cost.loc[(slot,b,20,layer,ch)]
                a,j,h = [get(k) for k in ('B','JCnative','JC50')]
                error = a.ulpBound+j.ulpBound
                delta = j.tv-a.tv
                rows.append(dict(slot=slot,ch=ch,B=a.tv,JCnative=j.tv,JC50=h.tv,delta=delta,
                    factor=j.tv/a.tv,bound=error,removed=(j.tv-h.tv)/delta,
                    syncDelta=get('JCnative','sync').tv-get('B','sync').tv,
                    passed=j.tv>=2*a.tv and delta>error and j.tv-h.tv>=.5*delta))
    pd.DataFrame(rows).to_csv(D/'screen.csv',index=False,float_format='%.9g')


def pictures():
    palette = dict(B='#384451',JCnative='#ce4d28',JC50='#00816b',V10='#6053b4',J='#6053b4')
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes = plt.subplots(3,2,figsize=(10,7),layout='constrained')
    for col,(v,side,i,b0) in enumerate([(8.7,'left',0,'J'),(9.25,'right',1,'V10')]):
        for b in ('B','JCnative','JC50',b0):
            path = r.OUT/f'{v}-final' if b=='B' else ROOT/f'{v}-final-{b}'
            z = r.c.read(path)
            t = z['t'][:,i]
            angles = np.degrees(z['joint'][:,i,3:].astype(float))
            d = (angles[:,0]-angles[:,1])/2
            speed = z['frequency'][:,i].astype(float)
            a = np.c_[d,speed,angles.mean(1)]
            if b=='B':
                ref = a
            for row,(l,h) in enumerate([(5,6),(5,7),(5,20)]):
                ax = axes[row,col]
                j = (t>=l)&(t<=h)
                y = (a-ref)[:,row] if row==0 else a[:,row]
                if row==2:
                    y = np.cumsum(abs(np.diff(y[j],prepend=y[j][0])))
                else:
                    y = y[j]
                ax.plot(t[j],y,color=palette[b],lw=1.35,label=b)
                ax.grid(alpha=.16)
                ax.set_ylabel(['Actual d minus B (deg)','Actual frequency (Hz)','Cumulative actual s TV (deg)'][row])
        axes[0,col].set_title(f'{v:.2f} m/s  /  {side}',loc='left',weight='bold')
        axes[0,col].legend(ncol=2,frameon=False,fontsize=8)
        axes[2,col].set_xlabel('Simulation time (s)')
    fig.savefig(D/'execution.png',dpi=145)
    plt.close(fig)
    fig,axes = plt.subplots(2,2,figsize=(10,5.4),layout='constrained')
    data = table('boundary')
    for col,side in enumerate(['left','right']):
        for b in ('B','JCnative','JC50','V10'):
            x = data[(data.slot=='9.25-'+side)&(data.branch==b)&data.t.between(12.6,16.6)]
            for ax,k in zip(axes[:,col],['cross','chi']):
                ax.plot(x.t,x[k].abs(),'.-',color=palette[b],label=b,lw=1.3)
        for ax,k,lim in zip(axes[:,col],['|Cross-track| (m)','|Course error| (deg)'],[.1,.2]):
            ax.axhline(lim,ls='--',color='#888888',lw=1)
            ax.set_ylabel(k)
            ax.grid(alpha=.16)
        axes[0,col].set_title('9.25 m/s  /  '+side,loc='left',weight='bold')
        axes[0,col].legend(ncol=2,frameon=False,fontsize=8)
        axes[1,col].set_xlabel('Beat end (s)')
    fig.savefig(D/'capture.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    check()
    pictures()
