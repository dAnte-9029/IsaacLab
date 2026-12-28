import pickle
from itertools import product
from index import *

K=[(0,0)]+[(a*k,b*k) for k in (10,20) for a,b in product([-1,1],repeat=2)]
with open(L/'tapes','rb') as fp: data=pickle.load(fp)
g=pd.read_pickle(L/'locked')
z=g[g['rank']>0]
main=z[~z.slow]
train=main[(main.family=='500')&(main['rank']<=np.where(main.group=='mixed',3,1))]
days=sorted(main.date.unique())


def center(day):
    a=train[train.date!=day].copy()
    assert a.date.nunique()==5 and not set(a.key)&set(main[main.date==day].key)
    cols=['L','R','rud']
    a[cols]=np.stack([data[i]['center'] for i in a.index])
    return a.groupby(['date','key'])[cols].mean().groupby(level=0).mean().mean().values

centers={day:center(day) for day in days}


def jobs(stage):
    if stage=='drive':
        flags=pd.read_parquet(L/'evalflags.parquet')
        a=flags[(flags.group=='mixed')&(flags.wind=='Wt')&(flags.rud==10)&(flags.branch=='4')&(flags.peakLag.abs()>=.02)&(flags.cycleGrowth>0)]
        for i in main[main.index.isin(a.i)&(main['rank']<=2)].sort_values(['rank','date']).index[:10]:
            day=g.at[i,'date']
            yield i,day,int(pd.read_csv(OUT/'maps.csv').set_index('day').at[day,'best']),10,'Wt','measured'
        return
    if stage=='fit':
        for day in days:
            for i in train.index[train.date!=day]:
                for j in range(9): yield i,day,j,0,'Wt','fit'
        return
    if stage!='pilot':
        maps=pd.read_csv(OUT/'maps.csv').set_index('day')
    for r in z.itertuples():
        i,day=r.Index,r.date
        pilot=r.group=='mixed' and r.rank==1
        if r.slow:
            if stage=='extra':
                for j in range(4): yield i,day,0,0,'Wt' if np.isfinite(data[i]['wind']).all() else 'W0','phase'+str(j)
            continue
        if stage=='pilot':
            if pilot: yield i,day,0,0,'Wt','N'
            continue
        best,alt=map(int,maps.loc[day,['best','alt']])
        if stage=='eval':
            if not pilot: yield i,day,0,0,'Wt','N'
            for rud in (-10,10):
                yield i,day,best,rud,'Wt','G'
                if r.family=='500': yield i,day,best,rud,'W0','G'
            if r.family=='500':
                yield i,day,best,0,'Wt','G'
                yield i,day,alt,0,'Wt','alt'
        if stage=='extra' and r.group=='mixed' and r.rank<=2:
            for tag in ['COM','long','late']:
                if tag=='long' and data[i]['long'] is None: continue
                if tag=='late' and (not np.isfinite(data[i]['late']) or data[i]['late']==data[i]['phi']):continue
                yield i,day,best,10,'Wt',tag
