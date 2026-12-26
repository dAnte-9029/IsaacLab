"""Frozen development cache and dense search, without outcome matching."""
import os
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import t01_contract as c
import t01_pairs as pairs
import t01_support as s
from t01_native import digest

ROOT = Path('logs/t01_r03')
TMP = Path(os.getenv('T02_ROOT', 'logs/t02_r01'))
OUT = Path(os.getenv('T02_OUT', 'docs/audits/2026-12-26-t02'))


def save(frame, name):
    frame.to_csv(OUT/(name+'.csv'), index=False, float_format='%.7g')


def lock():
    base = Path.home()/'flap-system-identification/dataset/velocity_rate_multistep_v1'
    assert digest(base/'dataset_manifest.json') == c.MANIFEST
    assert digest(base/'split_manifest.json') == json.loads((base/'dataset_manifest.json').read_text())['artifact_sha256']['split_manifest.json']
    rows = json.loads((base/'split_manifest.json').read_text())['assignments']
    allow = c.partition(rows)
    dev = {}
    for k, a in enumerate(r for r in rows if r['flight_id'] in allow):
        if allow[a['flight_id']] != 'dev':
            continue
        info = json.loads((ROOT/str(k)/'info.json').read_text())
        assert all(info[f] == a[f] for f in ['flight_date','flight_index']) and info['part']=='dev' and info['key']==k
        dev[k] = info
    path = 'index/supports.parquet'
    files = pd.read_csv('docs/audits/2026-12-26-t01-r03/files.csv')
    assert digest(ROOT/path)==files.set_index('path').loc[path,'sha256']
    m = pd.read_parquet(ROOT/path)
    assert len(dev)==82 and m.key.nunique()==81 and m.date.nunique()==13 and m.part.eq('dev').all()
    assert all(dev[k]['flight_date']==day for k,day in zip(m.key,m.date))
    return m,dev


def read(k, names):
    return {n:pd.read_parquet(ROOT/str(k)/(n+'.parquet')) for n in names.split()}


def dense(k):
    d = read(k,'state m s tas ref')
    st = d['state']
    a,o,_,x = s.candidates(st)
    pub = st.state_publication_us.values
    t = pub[o]
    tape = s.tape(d['m'],d['s'])
    x = np.concatenate([x,s.context(d,t)],2)
    masks = []
    ends = []
    for h in [500000,1000000]:
        b = pub.searchsorted(t+h)
        ok = (b<len(pub)) & s.fresh(tape,t,t+h) & np.isfinite(x).all((1,2))
        b = b.clip(max=len(pub)-1)
        ok &= (st.segment_id.values[o]==st.segment_id.values[b]) & s.clean(~st.valid_status | st.failsafe.astype(bool) | st.nav_state.ne(3),o,b)
        masks.append(ok)
        ends.append(np.maximum(t+h,st.support_end_us.values[b]))
    return x,t,tape,st.support_start_us.values[a],ends,masks


def search(keys):
    data = {k:dense(k) for k in keys}
    rows = []
    for ka,kb in combinations(keys,2):
        a,b = data[ka],data[kb]
        def feature(x):
            return np.c_[x[:,-1,:3]/.75,x[:,-1,7:10]/.75,x[:,-1,10:11]/.5,x[:,-1,11:15]/.05]
        coo = cKDTree(feature(a[0])).sparse_distance_matrix(cKDTree(feature(b[0])),1.000001,p=np.inf,output_type='coo_matrix')
        ii,jj = coo.row,coo.col
        for start in range(0,len(ii),2000):
            i,j = ii[start:start+2000],jj[start:start+2000]
            x,y = a[0][i],b[0][j]
            err = pairs.distance(x,y)
            dx = x-y
            tr = dx[:,-1]-dx[:,0]
            ref = np.linalg.norm(dx[:,:,16:],axis=2)
            extra = np.maximum.reduce([abs(dx[:,-1,15]),pairs.rms(dx[:,:,15],1),ref[:,-1],pairs.rms(ref,1),
                                       np.linalg.norm(tr[:,:3],axis=1),np.linalg.norm(tr[:,7:10],axis=1)])
            for z in np.flatnonzero((err<=pairs.PRIMARY).all(1)&(extra<=.75)):
                l,r = i[z],j[z]
                hist = pairs.coords(dx[z,:,11:15])
                for n,(h,ch) in enumerate([(500000,2),(1000000,0)]):
                    if not (a[5][n][l] and b[5][n][r]):
                        continue
                    # Each process owns its T01 difference kernel and duration.
                    pairs.H = h
                    amp,mean,dom = pairs.difference(a[2],b[2],a[1][l],b[1][r])
                    if dom[ch] and amp[ch]>=2*max(pairs.rms(hist)[ch],abs(hist[-1,ch])):
                        rows.append(dict(ms=h//1000,strict=(err[z]<=pairs.STRICT).all() and extra[z]<=.5,
                                         dist=pairs.rms(err[z]/pairs.PRIMARY),sign=np.sign(mean[ch]),
                                         a=ka,b=kb,t=a[1][l],u=b[1][r],lo=a[3][l],hi=a[4][n][l],
                                         left=b[3][r],right=b[4][n][r]))
    return rows


def select(g, unique):
    used = {}
    for r in g.sort_values(['dist','a','b','t','u']).itertuples():
        spans = [(r.a,r.lo,r.hi),(r.b,r.left,r.right)]
        if any(unique or (l<=y and h>=x) for k,l,h in spans for x,y in used.get(k,[])):
            continue
        for k,l,h in spans:
            used.setdefault(k,[]).append((l,h))
        yield r.Index


if __name__=='__main__':
    m,dev = lock()
    groups = [dict(zip(g.key,g.phase)) for _,g in m.drop_duplicates('key').query("hardware!=''").groupby(['date','firmware','controller','phase','hardware','ratio']) if len(g)>1]
    with ProcessPoolExecutor(6) as pool:
        matches = pd.DataFrame(sum(pool.map(search,groups),[]),columns='ms strict dist sign a b t u lo hi left right'.split())
    summary = []
    matches["keepFalse"] = matches["keepTrue"] = False
    for h in [500,1000]:
        for strict in [False,True]:
            g = matches[(matches.ms==h)&(matches.strict if strict else True)]
            ids = list(select(g,False))
            matches.loc[ids,'keep'+str(strict)] = True
            summary.append(dict(ms=h,strict=strict,raw=len(g),disjoint=len(ids),unique=len(list(select(g,True)))))
    matches.to_parquet(TMP/'pairs.parquet')
    save(pd.DataFrame(summary),'pairs')
    print(summary)
