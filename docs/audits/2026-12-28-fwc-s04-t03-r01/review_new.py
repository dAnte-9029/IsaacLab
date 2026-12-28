"""Read only native outputs, write paired TV screens and timing diagnostics."""
from study import D, ROOT, GROUPS, previous, pd, np, r, json
import matplotlib.pyplot as plt


def read(name):
    return pd.read_csv(D/(name+'.csv'))


def verify():
    ledger = read('ledger')
    assert ledger.branch.value_counts().to_dict()==dict(SPCnative=8,J=2)
    assert not ledger.duplicated(['slot','branch']).any()
    assert len(read('integrity'))==10 and len(read('recovery'))==16
    assert len(read('decomp'))==30 and read('decomp').residual.max()<1e-11
    force = {}
    for job in GROUPS:
        data = json.loads((ROOT/job/'force.json').read_text())
        assert data['version']=='G' and data['source']=='actual_joint_position'
        for key,j in zip(['rudder_rad','left_elevon_rad','right_elevon_rad'],[4,0,2]):
            assert data[key][0]==j and data[key][2]==data[key][3]
        force[job] = data
        z = np.load(ROOT/job/'run.npz')
        q = np.arange(len(z['source']))
        expected = q if job.endswith('-J') else q*50//60*60//50
        assert (z['source']==expected[:,None]).all()
        dt = len(q)//60
        signals = {k:np.column_stack(r.clock(dt,hz,delay)) for k,hz,delay in
                   [('X',50,.000492),('A',50,.000511),('W',100,.000081),('E',100,.01)]}
        if job.endswith('-J'):
            signals['V'] = np.column_stack(r.clock(dt,10))
            signals['dispatch'] = np.c_[q/60,q,q*8,q*8]
        else:
            signals['dispatch'] = np.column_stack(r.dispatch(dt))
        np.savez(ROOT/job/'clocks',**signals)
    (D/'force.json').write_text(json.dumps(force,indent=1)+'\n')


def screens():
    f_bound = max(read("actuators").f_cmd_max.max(),previous("actuators").f_cmd_max.max())
    cost = pd.concat([previous('cost'),read('cost')]).set_index(['slot','end','ch','branch','layer']).sort_index()
    rows = []
    for (slot,end,ch),g in cost.groupby(level=[0,1,2]):
        if ch=='turns':
            continue
        group = g.droplevel([0,1,2])
        base,joint = [group.loc[(k,'actual'),:] for k in ('B','JCnative')]
        delta = joint.tv-base.tv
        bound = base.ulpBound+joint.ulpBound
        for b in group.index.get_level_values(0).unique():
            if b=='B':
                continue
            act = group.loc[(b,'actual'),:]
            inc = act.tv-base.tv
            row = dict(slot=slot,end=end,ch=ch,branch=b,B=base.tv,joint=joint.tv,tv=act.tv,
                       delta=delta,bound=bound,inc=inc,incBound=act.ulpBound+base.ulpBound,
                       syncInc=group.loc[(b,'sync'),'tv']-group.loc[('B','sync'),'tv'],
                       removed=(joint.tv-act.tv)/delta if delta>bound else np.nan)
            for layer in ['calc','sent','recv']:
                diff = group.loc[(b,layer),'tv']-group.loc[('B',layer),'tv']
                row[layer] = diff
                # Paired worst-case float32 spacing at maximum frequency and below 1 rad per command.
                floor = 2*(end-5)*60*(np.spacing(np.float32(f_bound)) if ch=='f' else np.degrees(2**-24)*(2 if ch in ('L','R') else 1))
                row[layer+'Ratio'] = inc/diff if abs(diff)>floor else np.nan
            rows.append(row)
    screen = pd.DataFrame(rows)
    screen.to_csv(D/'screen.csv',index=False,float_format='%.10g')
    return screen


def figures(screen):
    palette = dict(B='#283848',V10='#b08000',J='#965299',JCnative='#d0411f',JC50='#5083c2',SPCnative='#008368')
    data = read('critical').query("clock=='common'")
    fig,axes = plt.subplots(3,2,figsize=(10,8),layout='constrained')
    for col,side in enumerate(['left','right']):
        axes[0,col].set_title('9.25 m/s  /  '+side)
        for ax,k,limit in zip(axes[:,col],['cross','chi'],[.10,.20]):
            for b,color in palette.items():
                s = data[(data.slot=='9.25-'+side)&(data.branch==b)]
                ax.plot(s.t,s[k].abs(),'.-',lw=1.3,label=b,color=color)
            ax.axhline(limit,ls='--',lw=1,color='gray')
            ax.set_ylabel('|Cross-track| (m)' if k=='cross' else '|Course error| (deg)')
            ax.grid(alpha=.16)
        axes[1,col].set_xlabel('B beat end (s)')
        ax = axes[2,col]
        s = screen[(screen.end==20)&(screen.ch=='fs'[col])&(screen.branch=='SPCnative')]
        x = np.arange(len(s))
        for shift,k,b in [(-.25,'B','B'),(0,'joint','JCnative'),(.25,'tv','SPCnative')]:
            ax.bar(x+shift,s[k],.24,color=palette[b])
        ax.set_xticks(x,s.slot,rotation=27)
        ax.set_ylabel(['Frequency TV (Hz)','Common angle TV (deg)'][col])
    axes[0,0].legend(frameon=False,ncol=3,fontsize=8)
    fig.savefig(D/'evidence.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    verify()
    figures(screens())
