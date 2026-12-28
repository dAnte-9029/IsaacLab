from stats import *

a=load('end')
x=a[a.tag.str.startswith('phase') & a.ms.eq(500)].copy()
x[['mae_'+k for k in primary]]=x[primary].abs()
group=['day','wind','key','i','branch']
assert x.groupby(group).size().eq(4).all()
fields=primary+['mae_'+k for k in primary]+['climb','hz','turn']
ensemble=x[x.ok].groupby(group)[fields].mean()
size=x.groupby(group).ok.sum()
ensemble=ensemble[size==4].reset_index()
save(daily_mean(ensemble,['wind','branch'],fields).reset_index(),'slow')

b=a[(a.group.str.startswith('motor'))&(a.ms>=500)].copy()
b['both']=b.groupby(['i','tag','branch','rud']).ok.transform('all')
x=b[b.both].copy()
fields=primary+['climb','turn','hz']
x[fields]=x[fields].abs()
save(daily_mean(x,model,fields).join(x.groupby(model+['day']).i.size().rename('paired')).reset_index(),'prefix')

base=pd.read_pickle(L/'base').join(z[['key','group','date','family','slow']],on='i')
base=base[~base.slow].rename(columns={'date':'day'})
base[['mae_'+k for k in primary]]=base[primary].abs()
by=['group','model']
save(mean(base,by,primary+['mae_'+k for k in primary]).join(base.groupby(by)[['mae_'+k for k in primary]].quantile(.9).add_prefix('p90_')).reset_index(),'baseline_summary')

# Check for dependence on flight-day weighting and command magnitude.
s=a[a.ms.eq(500)&a.group.isin(['mixed','small'])&a.ok].copy()
s[['mae_'+c for c in ['pitch','parallel','climb']]]=s[['pitch','parallel','climb']].abs()
out=[]
for tag,h in s[s.tag.isin(['G','N','alt'])].groupby(model):
    day=daily_mean(h,['tag'],['pitch','parallel','climb']).values
    lo,hi=interval(day)
    for j,c in enumerate(['pitch','parallel','climb']):
        out.append(dict(**dict(zip(model,tag)),metric=c,bias=day[:,j].mean(),negative=(day[:,j]<0).sum(),low=lo[j],high=hi[j]))
save(pd.DataFrame(out),'drift')
