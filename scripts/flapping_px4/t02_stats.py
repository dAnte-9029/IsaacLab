"""Within-flight, then equal-day paired risk and day-cluster intervals."""
from functools import lru_cache
import numpy as np
import pandas as pd
from t02_data import TMP,save
from t02_motion import Y


@lru_cache(None)
def bootstrap(n):
    return np.random.default_rng(20261226).multinomial(n,np.full(n,1/n),size=4000)/n


def strata(g,h,drive):
    yield 'all',g
    if h.startswith('pair'):
        return
    small = g.labels.eq('small')
    motor = g.labels.str.contains('motor[+-]')
    diff = g.labels.str.contains('diff[+-]')
    for name,mask in [('small',small),('motor',motor),('diff',diff)]:
        if mask.any() and (name!='diff' or h.startswith('500')):
            yield name,g[mask]
    if h not in ['500','1000','2000']:
        return
    active = diff if h=='500' else motor
    col = 'diff_mean' if h=='500' else 'motor_mean'
    for sign in [-1,1]:
        yield 'sign'+str(sign),g[active&(g[col]*sign>0)]
    if h=='2000' or g.clock.iloc[0]=='pub':
        return
    conditions = {}
    if h=='1000':
        conditions.update(withdraw=g.withdraw.eq(True),highF=g.f>=3.7,highM=g.M>=.65,
                          common=g.common_rms>=.04,climbing=g.preClimb>0,accelerating=g.preFront>0)
    if not drive and h=='500':
        conditions.update(positiveP=g.p0>0,braking=g.p0*g.diff_mean<0,risingP=g.preP>0,
                          refPositive=g.refP>0,rudder=g.rudder_rms>=.05,bankRight=g.roll0>0)
        for lo in [0,.25,.5,.75]:
            yield 'phase'+str(lo),g[active&g.phase0.ge(lo)&g.phase0.lt(lo+.25)]
        yield 'unknownPhase',g[active&g.phase0.isna()]
    for name,mask in conditions.items():
        yield name+'1',g[active&mask]
        yield name+'0',g[active&~mask]
    for site in ['8.7','9.25']:
        yield 'near'+site,g[active&g[site]]


def aggregate(g,cols,paired):
    e = g[cols]
    if paired:
        e = (e.mul(g.sideID,axis=0)).groupby(g.pair).sum(min_count=2)
        meta = g.drop_duplicates('pair').set_index('pair').loc[e.index]
        g = meta.assign(key=meta.index)
    return e,g


def score(df,drive,output=None):
    models = ['D0','D1H','D1U','D2H','D2U'] if drive else ['K','H','U']
    contrasts = [(0,2),(1,2),(0,4),(3,4),(2,4)] if drive else [(0,1),(0,2),(1,2)]
    summary,daily,check = [],[],[]
    for (clock,h),group in df.groupby(['clock','family']):
        paired = h.startswith('pair')
        if paired and drive and h!='pair1000':
            continue
        for label,g in strata(group,h,drive):
            if not len(g):
                continue
            key = dict(clock=clock,h=h,group=label)
            primary = label in ['all','diff','small','motor','sign1','sign-1']
            if drive:
                variables = ['hz','terminal','turn','circle','rad','trajectory','path'] if primary else ['hz','turn']
                if h.startswith('b') and not paired:
                    for m in models:
                        v = g[m+'_cross'].dropna()
                        check.append(dict(**key,model=m,n=len(g),crossed=len(v),bias=v.mean(),mae=v.abs().mean()))
            else:
                variables = Y if primary else (Y[:6] if h=='500' else Y[5:11])
            cols = [m+'_'+v for v in variables for m in models]
            e,meta = aggregate(g,cols,paired)
            # Shared scoring denominator for each quantity.
            values = e.values.reshape(len(e),len(variables),len(models))
            values[~np.isfinite(values).all(2)] = np.nan
            e = pd.DataFrame(values.reshape(len(e),-1),columns=cols,index=meta.index)
            keys = [meta.date,meta.key]
            signed = e.groupby(keys).mean().groupby(level=0).mean().mean()
            byflight = e.abs().groupby(keys).mean()
            days = byflight.groupby(level=0).mean()
            flights = byflight.groupby(level=0).count()
            n = e.groupby(meta.date).count()
            p90 = e.abs().quantile(.9)
            for v in variables:
                names = [m+'_'+v for m in models]
                d = days[names].dropna()
                if d.empty:
                    continue
                idx = names[0]
                rec = dict(**key,y=v,n=n[idx].sum(),units=flights[idx].sum(),days=len(d))
                if primary and (clock=='source' or h in ['500','1000']):
                    for day,row in d.iterrows():
                        daily.append(dict(**key,y=v,day=day,n=n.loc[day,idx],units=flights.loc[day,idx],
                                          **dict(zip(models,row)),**{models[j]+'vs'+models[i]:row.iloc[i]-row.iloc[j] for i,j in contrasts}))
                for m,col in zip(models,names):
                    rec[m] = d[col].mean()
                    rec[m+'Bias'] = signed[col]
                    rec[m+'P90'] = p90[col]
                for i,j in contrasts:
                    k = models[j]+'vs'+models[i]
                    x = d.values[:,i]-d.values[:,j]
                    rec[k] = x.mean()
                    rec[k+'Lo'],rec[k+'Hi'] = np.quantile(bootstrap(len(x))@x,[.025,.975])
                    if len(x)>1:
                        rec[k+'DeleteMin'] = (x.sum()-x.max())/(len(x)-1)
                        rec[k+'DeleteMax'] = (x.sum()-x.min())/(len(x)-1)
                    rec[k+'Worst'] = d.index[x.argmin()]
                    rec[k+'Positive'] = (x>0).sum()
                summary.append(rec)
    name = output or ('drive' if drive else 'motion')
    save(pd.DataFrame(summary),name)
    save(pd.DataFrame(daily),name+'_daily')
    if check:
        save(pd.DataFrame(check),'crossing')


if __name__=='__main__':
    for name in ['drive','motion']:
        score(pd.read_parquet(TMP/('calibrated.parquet' if name=='drive' else 'motion.parquet')),name=='drive')
