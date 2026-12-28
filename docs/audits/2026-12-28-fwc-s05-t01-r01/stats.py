from evaluate import cols
from plan import *

primary=['pitch','parallel','q']
repro=np.array([.00128,.000163,.000202])
keys=['group','ms','wind','tag','rud']
daily=keys+['day']
model=keys+['branch']
evidence=['pilot','eval','extra']


def load(name,stages=evidence):
    return pd.concat([pd.read_parquet(L/(stage+name+'.parquet')) for stage in stages],ignore_index=True)


def mean(x,by,values):
    return x.groupby(by+['day','key'])[values].mean().groupby(by+['day']).mean().groupby(by).mean()


def daily_mean(x,by,values):
    return x.groupby(by+['day','key'])[values].mean().groupby(by+['day']).mean()


def interval(arr):
    idx=np.random.default_rng(20261226).integers(len(arr),size=(4000,len(arr)))
    return np.percentile(arr[idx].mean(axis=1),[2.5,97.5],axis=0)


def contrasts(x):
    pairs=[]
    for left,right in [('0','M'),('M','4'),('0','4')]:
        a=x[x.branch==left]
        b=x[x.branch==right]
        j=a.merge(b,on=keys+['i','day','key'],suffixes=('A','B'),validate='one_to_one')
        j['pair']=left+right
        for col in primary:
            j[col]=j[col+'A'].abs()-j[col+'B'].abs()
            j['response_'+col]=j['pred_'+col+'B']-j['pred_'+col+'A']
        pairs.append(j)
    a=pd.concat(pairs,ignore_index=True)
    a['lost']=a.okA&~a.okB
    a['rescued']=~a.okA&a.okB
    a['ok']=a.okA&a.okB
    good=a[a.ok]
    by=keys+['pair']
    values=primary+['response_'+c for c in primary]
    counts=a.groupby(by+['day'])[['ok','lost','rescued']].sum()
    d=daily_mean(good,by,values)
    table=counts.join(d).join(good.groupby(by+['day']).key.nunique().rename('flights')).reset_index()
    out=[]
    for k,y in table.groupby(by):
        for sub in [False,True]:
            h=y[y.flights>=2] if sub else y[y.ok>0]
            if not len(h):continue
            m=h[primary].values
            lo,hi=interval(m)
            for j,c in enumerate(primary):
                v=m[:,j]
                loo=(v.sum()-v)/max(len(v)-1,1)
                better=(v>0).sum()
                worse=(v<0).sum()
                label='?'
                if (h.flights>=2).sum()>=4:
                    if better>len(v)/2 and lo[j]>0 and min(loo)>0 and not y.lost.sum() and v.mean()>repro[j]:label='better'
                    if worse>len(v)/2 and hi[j]<0 and max(loo)<0 and not y.rescued.sum() and -v.mean()>repro[j]:label='worse'
                out.append(dict(**dict(zip(by,k)),dense=int(sub),metric=c,days=len(h),flights=h.flights.sum(),windows=h.ok.sum(),
                                D=v.mean(),low=lo[j],high=hi[j],positive=better,looMin=min(loo),looMax=max(loo),
                                response=h['response_'+c].mean(),lost=h.lost.sum(),rescued=h.rescued.sum(),screen=label))
    return table,pd.DataFrame(out)


def summary(x):
    x=x.copy()
    x['common']=x.groupby(keys+['i']).ok.transform('all')
    arr=[]
    for pool in ['ok','common']:
        a=x[x[pool]]
        result=mean(a,model,cols)
        absx=a.copy()
        absx[cols]=a[cols].abs()
        result=result.join(mean(absx,model,cols).add_prefix('mae_'))
        result=result.join(absx.groupby(model)[cols].quantile(.9).add_prefix('p90_'))
        result=result.join(a.groupby(model).agg(valid=('i','size'),flights=('key','nunique'),days=('day','nunique')))
        result=result.join(x.groupby(model).size().rename('run'))
        arr.append(result.assign(pool=pool).reset_index())
    return pd.concat(arr)


def main_tables():
    e=load('end')
    flags=load('flags')
    core=e[~e.tag.str.startswith('phase') & (e.ms>=500)].copy()
    a=core[core.tag.isin(['G','N','alt'])].copy()
    print(flags.groupby(['tag','wind','branch']).agg(n=('i','size'),failure=('fail','count'),route=('route','count'),sat=('sat','sum'),clip=('clip','sum')))
    assert len(flags[flags.tag.isin(['G','N','alt'])])==94*20+22*8
    tab,pairs=contrasts(a)
    save(tab,'paired_days')
    save(pairs,'paired')
    save(summary(a),'summary')
    counts=a.groupby(model+['day']).agg(run=('i','size'),valid=('ok','sum'),flights=('key','nunique'))
    b=a[a.ok].copy()
    b[['mae_'+c for c in primary]]=b[primary].abs()
    save(counts.join(daily_mean(b,model,primary+['mae_'+c for c in primary]+['climb','roll','turn','hz'])).reset_index(),'days')
    base=pd.read_pickle(L/'base').join(z[['key','group','date','family','slow']],on='i')
    base[primary]=base[primary].abs()
    base=base.rename(columns={'date':'day'})
    save(daily_mean(base,['group','family','model','slow'],primary).reset_index(),'baselines')
    fields=['fail','leave','ground','tilt','route','heightTask','timeout','contact','nonfinite','motor','tail']
    by=['group','wind','tag','rud','branch','day']
    fg=flags.groupby(by)
    save(fg[fields].count().join(fg[fields].min().add_prefix('first_')).join(fg[['clip','sat']].sum())
         .join(fg.size().rename('run')).join(fg['last'].min()).reset_index(),'failures')
    save(mean(flags,by[:-1],['lag','lim','vPoint','vSystem','s0','d0','sEnd','dEnd','peakLag','cycleGrowth','qRMSE','qInt','coupling','obsCoupling']).reset_index(),'mechanism')
    subset=e[e.group.eq('mixed')&e.ok & ~e.tag.str.startswith('phase')].copy()
    pre=['start_','end_','pub_']
    vec=['vector','projection','sideVector','sideProject']
    values=primary+[p+c for p in pre for c in primary]
    subset[['abs_'+c for c in values]]=subset[values].abs()
    save(mean(subset,model,values+['abs_'+c for c in values]+vec+['climb','height','vzInt','deriv','front','tas','turn','hz']).reset_index(),'timing')
    slow=e[e.tag.str.startswith('phase')&e.ms.eq(500)]
    save(daily_mean(slow[slow.ok],['wind','tag','branch'],primary+['climb','hz','turn']).reset_index(),'phase')
    s=slow[slow.ok].groupby(['day','i','wind','branch'])[primary]
    save((s.max()-s.min()).groupby(['day','wind','branch']).mean().reset_index(),'spread')
    diag=core[core.i.isin(core[core.tag=='COM'].i)&core.wind.eq('Wt')&core.rud.eq(10)]
    dx=diag.merge(diag[diag.tag=='G'],on=['i','branch'],suffixes=('','_ref'))
    for c in primary:dx[c+'_change']=dx['pred_'+c]-dx['pred_'+c+'_ref']
    save(daily_mean(dx,['tag','branch'],primary+[c+'_change' for c in primary]).reset_index(),'sensitivity')
    print(pairs.query("group=='mixed' and dense==0")[['wind','tag','rud','pair','metric','D','low','high','response','screen']].round(5).to_string(index=False))


if __name__=='__main__': main_tables()
