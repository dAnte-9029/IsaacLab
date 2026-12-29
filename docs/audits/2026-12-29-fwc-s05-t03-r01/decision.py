import json
from measure import pd,np,out,metrics,names
from stats import interval
from groups import groups


def tables(df):
    scores=[]
    daily=[]
    for (group,ms),z in df.groupby(['group','ms']):
        common=z[~z.groupby('i').fail.transform('any')]
        assert common.i.nunique()==z.i.nunique()  # this archive has no failures
        cols=metrics+['dr','ds']+['total'+c for c in 'XYZ']+['tail'+c for c in 'XYZ']
        rmse=['rmse_'+c for c in metrics]
        b=pd.concat([common[cols+rmse],common[metrics].abs().add_prefix('mae_')],axis=1)
        a=b.groupby([common.day,common.key,common.wind]).mean().groupby(level=[0,2]).mean()
        a['n']=common.groupby(['day','wind']).size()
        a['flights']=common.groupby(['day','wind']).key.nunique()
        a[['leave','fail']]=z.groupby(['day','wind'])[['leave','fail']].sum()
        a=a.unstack('wind')
        for dense in (0,1):
            d=a[a['flights'].Wt>dense]
            if not len(d):
                continue
            p=common[common.day.isin(d.index)]
            p=p[metrics].abs().groupby(p.wind).quantile(.9)
            gains=np.stack([(d['mae_'+c].Wt-d['mae_'+c].Wbeta) for c in metrics],axis=1)
            lo,hi=interval(gains)
            for j,c in enumerate(metrics):
                m=d['mae_'+c]
                v=gains[:,j]
                loo=(v.sum()-v)/(len(v)-1) if len(v)>1 else np.full(len(v),np.nan)
                screen=(d.flights.Wt>=2).sum()>=4 and (v>0).sum()>len(v)/2 and lo[j]>0 and loo.min()>0
                row=dict(group=group,ms=ms,dense=dense,metric=c,days=len(d),n=d.n.Wt.sum(),
                         **m.mean(),gain=v.mean(),pct=100*v.mean()/m.Wt.mean(),lo=lo[j],hi=hi[j],
                         positive=(v>0).sum(),looMin=loo.min(),looMax=loo.max(),screen=screen)
                for w in names:
                    for label,values in [('bias',d[c]),('rmse',d['rmse_'+c])]:
                        row[label+w]=values[w].mean()
                    row['p90'+w]=p.loc[w,c]
                    row['leave'+w]=d.leave[w].sum()
                    row['fail'+w]=d.fail[w].sum()
                scores.append(row)
                if group=='mixed' and ms==500:
                    for day,gain,omit in zip(d.index,v,loo):
                        daily.append(dict(dense=dense,day=day,n=d.n.Wt[day],flights=d.flights.Wt[day],
                                          metric=c,**m.loc[day],gain=gain,omit=omit))
        a.stack('wind',future_stack=True).assign(group=group,ms=ms).reset_index().to_pickle(out/f'{group}{ms}')
    return pd.DataFrame(scores),pd.DataFrame(daily)


def decide(s):
    decisions=[]
    for dense in (0,1):
        h=s[(s.group=='mixed')&(s.dense==dense)].set_index(['ms','metric'])
        yaw=h.loc[500].loc['yaw']
        pitch=h.loc[500].loc['pitch']
        if not dense:
            np.testing.assert_allclose([yaw.Wt,pitch.Wt,h.loc[500].loc['roll'].Wt],[18.067,10.788,8.502],atol=.0006)
        guard={k:bool(h.loc[500].loc[k].pct>=-5) for k in metrics[1:10]}
        decisions.append(dict(dense=dense,heading=bool(yaw.screen and yaw.pct>=20 and yaw.Wbeta<yaw.Wmirror
                                                       and yaw.failWbeta==0),guards=guard,
                              longitudinal=bool(pitch.screen and pitch.pct>=20 and
                                                (h.loc[200].loc[['pitch','Q'],'gain']>0).all())))
    return dict(tests=decisions,transfer=all(d['heading'] and all(d['guards'].values()) for d in decisions))


if __name__=='__main__':
    df=pd.concat([pd.read_pickle(out/k) for k in ('old','new')],ignore_index=True)
    s,d=tables(df)
    decision=decide(s)
    print(s.query("group=='mixed' and dense==0 and (ms==500 or metric in ['pitch','Q','q'])").iloc[:,:16].round(4).to_string(index=False))
    print(decision)
    with (out/'decision.json').open('x') as f:
        json.dump(decision,f,indent=2)
    for k,v in dict(summary=s,paired=d,groups=groups(df)).items():
        v.to_pickle(out/k)
