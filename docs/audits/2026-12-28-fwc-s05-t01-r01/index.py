"""Causal E5 adapter. No use of onboard phase or of non-development keys."""
from pathlib import Path
import hashlib
import json
from collections import Counter
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
from t02_data import ROOT, read, s
from t02_prepare import clock, valid, held
from t02_drive import c1

import os
OUT = Path(os.environ.get('S05_OUT',Path(__file__).parent))
L = Path(os.environ.get('S05_LOCAL','logs/fwc_s05_t01'))
C = Path('logs/t02_r01')
F = pd.read_csv('docs/audits/2026-12-26-t02/folds.csv').set_index('day')[['a','b']]
cap = {'mixed':8,'diff+':2,'diff-':2,'small':4,'motor+':2,'motor-':2}
names = 'p q w f e h m s tas state vert'
V = ['vx','vy','vz']
Q = ['q[1]','q[2]','q[3]','q[0]']
W = ['xyz[0]','xyz[1]','xyz[2]']


def save(df,name):
    df.to_csv(OUT/(name+'.csv'),float_format='%.8g',index=False,mode='x')


def order(g,limit):
    flights,phases = Counter(),Counter()
    left = list(g.itertuples())
    for i in range(min(limit,len(left))):
        r = min(left,key=lambda z:(flights[z.key],phases[z.bin],z.uid))
        flights[r.key]+=1
        phases[r.bin]+=1
        left.remove(r)
        yield r.Index,i+1


def lock():
    g = pd.read_parquet(C/'locked.parquet')
    base = pd.read_parquet(ROOT/'index/supports.parquet')
    assert base.part.eq('dev').all() and base.key.nunique()==81 and base.date.nunique()==13
    assert set(base.date)==set(F.index) and all(d.startswith('2026-09-') and d[-2:] not in ('27','29') for d in F.index)
    g = g[g.family.isin(['500','1000'])].copy()
    orig = base[base.family.isin(['500','1000']) & base.status.eq('ok')]
    fields = 'key date flight_index family origin start t support stop labels'.split()
    assert set(map(tuple,orig[fields].values))==set(map(tuple,g[fields].values))
    assert g.part.eq('dev').all() and g.version.eq('E5').all()
    g['uid'] = [hashlib.sha256(f'20261228:{k}:{o}:{h}'.encode()).hexdigest()[:16]
                for k,o,h in zip(g.key,g.origin,g.family)]
    assert g.uid.is_unique
    g['group'] = g.labels.str.split('|',regex=False).str[0]
    g.loc[(g.family=='500')==g.group.str.startswith('motor'),'group']='other'
    g.loc[~g.group.isin(cap),'group']='other'
    obs = pd.read_parquet(C/'observation.parquet').query("clock=='source'").loc[g.index]
    assert (g.t==obs.t).all() and (g.key==obs.key).all()
    for col in ['posOK','attOK','rateOK']:
        g[col]=obs[col]
    g['scoreOK']=g.posOK & g.attOK & g.rateOK
    for k,b in g.groupby('key'):
        info=json.loads((ROOT/str(k)/'info.json').read_text())
        assert info['part']=='dev' and info['key']==k and b.date.eq(info['flight_date']).all() and b.flight_index.eq(info['flight_index']).all()
        d=read(k,names)
        st,e,f,h=[d[x] for x in ['state','e','f','h']]
        t=b.t.values
        pub=st.state_publication_us.values
        o=b.origin.values.astype(int)
        assert (pub[o]==t).all() and np.isin(t,d['p'].timestamp_us).all()
        a=pub.searchsorted(t-500000,'right')-1
        assert (st.segment_id.values[a]==st.segment_id.values[o]).all()
        tape=s.tape(d['m'],d['s'])
        hist=s.fresh(tape,t-500000,t)&valid(clock(e),t-500000,held(e.availability_us.values,clock(e),t),30000,
                          (np.diff(e.total_count.astype(float))<0)|(np.diff(e.total_count.astype(float))>2048))
        hist &= valid(f.availability_us.values,t-500000,held(f.availability_us.values,f.availability_us.values,t),30000,
                      (f.frequency_hz.values[1:]<=0)|~np.isfinite(f.frequency_hz.values[1:]))
        g.loc[b.index,'hist']=hist
        g.loc[b.index,'cmd']=s.fresh(tape,t,b.stop.values)
        ht=h.timestamp_us.values
        if len(ht):
            assert (h.timestamp_sample_us<0).all() and (np.diff(ht)>0).all()
        bridge={98734722,104517960}<=set(ht)
        g.loc[b.index,'bridge']=bridge & (b.start<=104517960)&(b.support>=98734722)
        et=clock(e)
        last=held(e.availability_us.values,et,t)
        H=ht[ht.searchsorted(np.minimum(last,t),'right')-1] if len(ht) else t-999999
        ok=(H<=last)&(H>t-450000)&(H>=pub[a])
        g.loc[b.index,'H']=np.where(ok,H,np.nan)
        phase=(np.interp(last,et,e.total_count)-np.interp(H,et,e.total_count))/(4096*b.ratio.values)+b.f0.values*(t-last)*1e-6
        g.loc[b.index,'phi']=np.where(ok,phase%1,np.nan)
        g.loc[b.index,'extra_ms']=(t-last)/1000
    for col in ['hist','cmd','bridge']:
        g[col]=g[col].astype(bool)
    g['source']=g.phi.notna()
    g['bin']=np.floor(g.phi.fillna(-.25)*4).astype(int)
    g['ready']=g['hist']&g.cmd&~g.bridge
    g['rank']=0
    g['slow']=False
    for (day,group),b in g[g.ready & g.group.ne('other')].groupby(['date','group']):
        slow=not g[g.date==day].source.any()
        if slow and group!='mixed': continue
        for j,i in order(b if slow else b[b.source],2 if slow else cap[group]):
            g.loc[j,['rank','slow']]=[i,slow]
    return g


def inputs(r,d,n=30,delay=0):
    t=r.t
    ticks=t+np.arange(-n,int(r.family)*60//1000)*1e6/60
    tape=s.tape(d['m'],d['s'])
    nt,raw,age=tape
    u=held(nt,raw,ticks)
    ages=ticks-held(nt,nt-age,ticks)
    assert max(ages)<=160000
    edges=np.r_[t-500000,nt[(nt>t-500000)&(nt<t)],t]
    center=np.diff(edges)@held(nt,raw,edges[:-1])[:,1:]/500000
    z={}
    for key,cols in [('p',V),('q',Q),('w',W),('f',['frequency_hz']),('e',['total_count'])]:
        frame=d[key]
        av=frame.availability_us.values if key in 'fe' else frame.timestamp_us.values
        j=av.searchsorted(t,'right')-1
        z[key]=frame[cols].values[j].astype(float)
        z[key+'age']=(t-clock(frame)[j])/1000
    assert z['page']>=0 and abs(z['f'][0]-r.f0)<1e-6
    st=d['state']
    seed=held(st.state_publication_us.values,st.flap_frequency_hz.values,ticks[0])
    if n==30: assert abs(seed-r.seed)<1e-6
    e=d['e']
    et=clock(e)
    j=e.availability_us.values.searchsorted(t,'right')
    ht=d['h'].timestamp_us.values
    h=ht.searchsorted(min(t-delay,et[j-1]),'right')-1
    phi=double=np.nan
    if h>=0 and t-ht[h]<450000:
        c=np.interp(ht[max(h-1,0):h+1],et[:j],e.total_count.values[:j])/(4096*r.ratio)
        phi=((z['e'][0]/(4096*r.ratio)-c[-1])+r.f0*z['eage']/1000)%1
        if h and ht[h-1]>=r.start and np.diff(d['h'].pulse_count.values[h-1:h+1])[0]==1:
            double=c[-1]-c[0]-1
    if not r.slow and not delay: np.testing.assert_allclose(phi,r.phi,atol=1e-9)
    a=d['tas']
    at=a.timestamp_us.values
    pt=d['p'].timestamp_us.values
    edges=np.unique(np.clip(np.r_[pt,at],t-500000,t))
    i=at.searchsorted(edges[:-1],'right')-1
    tas=a.true_airspeed_m_s.values[i]
    wind=np.full(3,np.nan)
    if i.min()>=0 and (edges[1:]-at[i]<=200000).all() and (tas>0).all() and len(set(a.airspeed_source.values[i]))==1 and a.airspeed_source.values[i[0]] in (1,2,3):
        weights=np.diff(edges)/500000
        v=weights@held(pt,d['p'][V].values,edges[:-1])
        rad=(weights@tas)**2-v[2]**2
        if rad>=0 and np.linalg.norm(v[:2])>0:
            wind=np.r_[v[:2]*(1-np.sqrt(rad)/np.linalg.norm(v[:2])),0]
    missed=[]
    for key in ['m','s']:
        frame=d[key]
        times=frame.timestamp_us.values
        ids=times.searchsorted(ticks[n:],'right')-1
        changes=np.flatnonzero((frame.filter(regex='control').diff()!=0).any(axis=1)&(times>t)&(times<r.stop))
        missed.append(len(set(changes)-set(ids)))
    return dict(**z,wind=wind,seed=seed,u=u,center=center,phi=phi,double=double,age=max(ages)/1000,missed=missed)


if __name__=='__main__':
    g=lock()
    print(g.groupby('date')[['hist','source','bridge','cmd','scoreOK']].sum())
    print(pd.crosstab(g.date[g['rank']>0],g.group))
    g.to_pickle(L/'locked')
