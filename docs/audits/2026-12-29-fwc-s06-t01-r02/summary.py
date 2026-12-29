from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).parent
old=root.with_name(root.name[:-1]+'1')
keys=['day','wind','span']
def read(name,path=root):
    return pd.read_csv(path/(name+'.csv'))
def index(name,path=root):
    return read(name,path).set_index(keys)
def summarize():
    z=index('segments')
    prior=index('segments',old).loc[z.index]
    cols='Q theta minus feedback tail net yaw dvX dvU relative config attitude RD eps'.split()
    p=read('parts')
    wing=p[p.item.isin(['left','right'])].groupby(keys).sum(numeric_only=True)
    full=z[cols].join(wing[['Q','new','prior','FK','RK','K','projection','load','arm','couple']].add_prefix('wing'))
    valid=z.gate.eq(1)&z.covered.eq(1)
    compare=full[valid].join(prior[cols].add_prefix('old'))
    for k in cols:
        compare['delta'+k]=compare[k]-compare['old'+k]
        compare['betaMinusT_'+k]=compare[k]-compare[k].xs('Wt',level='wind').reindex(compare.index.droplevel('wind')).values
    compare.loc[compare.index.get_level_values("wind")=="Wt",["betaMinusT_"+k for k in cols]]=np.nan
    compare.to_csv(root/'comparison.csv',float_format='%.9g')
    def show(x):
        print(x.round(5).to_string())
    show(full.xs('main',level='span'))
    for x in [prior,z]:
        show(x.xs('main',level='span')[cols].groupby('wind').mean())
        show(x.xs(('Wt','main'),level=['wind','span'])[cols].head(2))
    for name in ['early','mid']:
        show(full.xs(('Wt',name),level=['wind','span'])['Q theta minus feedback tail wingQ wingprior wingnew wingFK wingRK wingK yaw'.split()])
    show(index('impulse').xs('main',level='span').reset_index().groupby(['wind','item'])[['front','up','pitch']].mean().query("item in ['feedback','net','Rneed','Rstate','RI']"))
    show(index('bounds').xs(('Wt','main'),level=['wind','span'])[['kind','minus','feedback','net','gap','Q']])
    show(index('sumcheck').abs().max())
if __name__=='__main__':
    summarize()
