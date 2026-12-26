"""Acceptance checks on compact products and local paired arrays."""
from t04_tables import *
from t02_data import read
from t02_prepare import clock


def table(name):
    return pd.read_csv(out/(name+'.csv'))


def verify():
    for mode in ['pulse','shoot','variant']:
        assert (root/mode/'DONE').exists()
    a=table('balance')
    assert len(a)==36
    for cols,tol in [('PxErr PyErr PzErr',.0001),('HxErr HyErr HzErr',.0005),
                     ('workError',.0005),('driveErrorW',.004),('reconF reconM',.0001)]:
        assert a[cols.split()].abs().values.max()<tol
    p=table('projection')
    for part,source,cols,target in [('net','bodies','Fworldx Fworldy Fworldz Fflux Ffluy Ffluz Fpathx Fpathy Fpathz','X Y Z u v w T L N'),
                                    ('wing','stations','sumx sumy sumz','X Y Z')]:
        group=['name','beat']
        actual=table(source).groupby(group)[cols.split()].sum()
        expect=p[p.part==part].set_index(group).loc[actual.index,target.split()]
        np.testing.assert_allclose(actual,expect,atol=.0001)
    for mode,n in [('shoot',16),('variant',20)]:
        df=table(mode)
        assert len(df)==n and df.name.is_unique
        assert (df['rank']==13-df.name.str.endswith('trim').astype(int)).all()
        assert (df.passed==~df.name.str.startswith('three28')).all()
        assert np.all((df[KEYS].values>=LO-1e-6)&(df[KEYS].values<=HI+1e-6))
        z=dict(np.load(root/mode/'check.npz'))
        for key in ['request','history','joint','joint_velocity','phase','frequency','omega','velocity','quat']:
            v=z[key][0]
            np.testing.assert_allclose(v[:n],v[n:2*n],atol=1e-6)
        for i,row in df.iterrows():
            for k in [i,i+n]:
                # Compare the corrected base load to its unforced twin at release.
                assert np.array_equal(z['request'][:,i],z['request'][:,k])
                if k==i+n:
                    np.testing.assert_allclose(z['link'][0,i,0,:3]-z['link'][0,k,0,:3],
                        xyz(z['quat'][0,i]).inv().apply([row.Fx,0,row.Fz]),atol=2e-5)
    z=dict(np.load(root/'pulse/flight.npz'))
    assert not z['flags'].any() and not z['clipped'].any()
    assert np.all(np.diff(z['episode'],axis=0)>=0)
    for i in range(104):
        j=i//13*13
        t=z['starts'][i]*8
        np.testing.assert_array_equal(z['history'][:t+1,i],z['history'][:t+1,j])
        assert len(sections(z['phase'][t:t+577,i]))>=4
        assert abs(z['phase'][t,i]-(j//13%4)*np.pi/2)<z['frequency'][0,i]*np.pi/60
        np.testing.assert_array_equal(z['request'][t+96:,i],z['request'][t+96:,j])
    assert len(table('pulse').query("kind=='raw'"))==104*7
    counts={}
    flights=[]
    for label in ['diff','motor']:
        d=pd.read_parquet(root/(label+'.parquet'))
        assert d.date.str.startswith('2026-09-').all() and not d.date.str.endswith(('-27','-29')).any()
        for k,g in d[d.hallOK].groupby('key'):
            h=read(k,'h')['h']
            index=clock(h).searchsorted(g.t,'right')-1
            assert (index>=0).all() and (h.timestamp_us.values[index]<=g.t).all()
        counts[label]=[len(d),int(d.context.sum()),int(d.hallOK.sum())]
        for col in ('p intP roll r yaw'.split() if label=='diff' else 'pitch front height tas climb q'.split()):
            means=d[d.context].groupby(['key','positive'])[col].mean().unstack()
            gap=(means[True]-means[False]).dropna()
            flights.append(dict(group=label,response=col,flights=len(means),both=len(gap),positive=(gap>0).sum(),
                                median=gap.median(),p10=gap.quantile(.1),p90=gap.quantile(.9)))
    save(flights,'flights')
    result=dict(casesA1=9,shootPass=14,shootTotal=16,variantPass=20,trajectories=104,
                counts_all_context_hall=counts,force_couple_error=np.loadtxt(root/'shoot/errors').tolist())
    (out/'acceptance.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


def plot():
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout='constrained')
    x=table('shoot').set_index('name')
    a,b,c,d=axes.flat
    for code,color,label in [('S','#186c88','free common'),('M','#c66525','fixed common')]:
        q=x.loc[[s+'_'+code for s in ['natA_origin','natA_high','threeB_high','three28_high']]]
        a.scatter(q.Fx[:-1],q.Fz[:-1],color=color,label=label)
        a.scatter(q.Fx.iloc[-1],q.Fz.iloc[-1],color=color,marker='x')
    for name,tag in zip(q.index,['natural','A','B','28 failed']):
        a.annotate(tag,(q.loc[name].Fx,q.loc[name].Fz),xytext=(4,3),textcoords='offset points')
    a.set(xlabel='Forward force (N)',ylabel='Upward force (N)',xlim=(-.06,1.7),title='Level-flight reactions')
    a.legend(frameon=False)
    m=table('variant').set_index('name')
    for name,label in [('i-','-1 deg'),('i+','+1 deg'),('t-','33 deg'),('t+','37 deg'),('base','C1')]:
        r=m.loc[name+'_natA_high_M'] if name!='base' else x.loc['natA_high_M']
        b.scatter(r.Fz,r.My)
        offset={'t-':(-43,9),'t+':(8,8),'base':(-6,-17)}.get(name,(5,4))
        b.annotate(label,(r.Fz,r.My),xytext=offset,textcoords='offset points')
    b.set(xlabel='Upward force (N)',ylabel='Nose-up couple (N m)',title='A, fixed common',xlim=(-4.3,-1.5),ylim=(.03,.19))
    z=dict(np.load(root/'pulse/flight.npz'))
    for j in range(4):
        k=j*13
        t=z['starts'][k]*8
        f=lambda i:curve(state(z,k+i)[t:t+577])
        for ax,i,col in [(c,5,1),(d,1,10)]:
            ax.plot(np.arange(577)/480,(f(i)-f(i+1))[:,col]/2,label=f'{j} / 4')
            if j==0:
                ax.axvspan(0,.2,color='#eee')
                ax.axhline(0,color='#777',lw=.6)
    c.set(xlabel='Time (s)',ylabel='Odd change in p (rad/s)',title='8.70 m/s, differential')
    d.set(xlabel='Time (s)',ylabel='Odd pitch (deg)',title='8.70 m/s, frequency')
    c.legend(ncol=2,frameon=False)
    fig.savefig(out/'diagnostics.png',dpi=140)


if __name__=='__main__':
    verify()
    plot()
