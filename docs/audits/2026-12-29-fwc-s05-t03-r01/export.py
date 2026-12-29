from measure import out,Path,pd,np,metrics
import json

def save(a,name):
    a.to_csv(out/(name+'.csv'),index=False,float_format='%.7g')


def load(name):
    return pd.read_pickle(out/name)


def report():
    wind=load('wind')
    a=wind.query("wind=='Wbeta'").set_index('i')
    b=wind.query("wind=='Wmirror'").set_index('i')
    np.testing.assert_array_equal(a.delta,-b.delta)
    np.testing.assert_allclose(a.dv,b.dv,atol=1e-12)
    assert not a.fallback.any() and (a.dv>0).all() and a.limit.sum()==39
    save(wind.drop(columns=['i','key','t']),'winds')
    for k in ('summary','paired','groups'):
        save(load(k),k)
    save(pd.concat([load(g+str(ms)) for g in wind.group.unique() for ms in (100,200,500)]),'daily')
    nm=pd.concat([load('old'),load('new')])
    assert len(nm)==846 and not nm.fail.any()
    print(nm.query("ms==500").groupby('wind').leave.sum())
    clock=load('clock').merge(a[['day','window']],left_on='i',right_index=True)
    save(
         clock.join(load('old').query('ms==500').set_index('i').filter(regex='Close|Jump|closure'),on='i').drop(columns='i'),'closure')
    if not json.loads((out/'decision.json').read_text())['transfer']:
        return
    df=load('g')
    assert len(df)==5076 and not df.fail.any()
    cols=metrics
    by=['group','ms','wind','rud','branch']
    x=pd.concat([df[cols+['dr','ds','totalY','tailY']],df[cols].abs().add_prefix('mae_'),
                 df[['rmse_'+c for c in cols]]],axis=1)
    z=x.groupby([df[c] for c in by+['day','key']]).mean().groupby(level=by+['day']).mean()
    u=z.groupby(level=by).mean().join(df.groupby(by)[['fail','leave']].sum())
    u=u.join(df[cols].abs().groupby([df[c] for c in by]).quantile(.9).add_prefix('p90_'))
    save(u.reset_index(),'absolute')
    s=load('commands')
    save(s.query("ms==500 and (dense==0 or group=='mixed') and metric in @cols").query(
        "group=='mixed' or metric in ['pitch','yaw','roll','parallel','q','r']"),'commands')
    save(load('command_days'),'command_days')
    print(u.reset_index().query("group=='mixed' and branch=='4' and ms in [200,500]")[
        ['ms','wind','rud','pitch','Q','mae_pitch','mae_Q','mae_q','leave']].round(4).to_string(index=False))
    print(s.query("group=='mixed' and wind=='Wbeta' and pair=='04' and dense==0 and ms==500 and metric in ['yaw','pitch','q','climb']")[
        ['rud','metric','gain','low','high','positive']].round(5))
    print(load('command_days').query("wind=='Wbeta' and pair=='04'")[['day','rud','gain_yaw','gain_pitch','gain_q']].round(4))
    print(s.query("group=='mixed' and wind=='Wt-beta' and dense==0 and ms==500 and metric in ['yaw','roll','pitch']").
          pivot(index=['rud','pair'],columns='metric',values='pct').round(3))

if __name__=='__main__':
    report()
