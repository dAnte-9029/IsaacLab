"""Development-only checks for the T05 review path."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/flapping_px4'))
import t05_data as data
import t05_model as model
from t05_summary import risk, scores, contrasts


def test_partition():
    r = dict(split='train',flight_date='2026-09-13',part='dev')
    data.authorize(r,False)
    for row,review in [(r,True),(dict(r,split='test'),False),(dict(r,flight_date='2026-09-27'),False),
                       (dict(r,part='review',flight_date='2026-10-01'),True)]:
        with pytest.raises(ValueError):
            data.authorize(row,review)


def test_timing():
    t = np.array([0,10,15,20])
    raw = np.tile(np.array([1,2,3,99])[:,None],(1,4))
    np.testing.assert_allclose(model.prep.blocks(t,raw,np.array([[0,5,10,15,20]]))[0,:,0],[0,0,1,2])
    m = np.full((2,150),.6)
    m[1,42:] = .9
    f = np.full(2,3.)
    for hold in [True,False]:
        p,z,_ = model.drive.c1([0,5],m,f,f,hold)
        np.testing.assert_allclose(p[0,:13],p[1,:13])
        assert (p[1,60]>p[0,60]) != hold
        assert abs(np.diff(z)).max()<=2/60+1e-12


def test_weighting():
    g = pd.DataFrame(dict(unit=['A','A','B'],H_y=[1,1,5],U_y=[2,2,0]))
    r,_ = risk(g,['H','U'],'y')
    assert r['vsH']==2 and r['minDropH']==-1
    x = np.arange(30.).reshape(10,3)
    w = np.ones(10)/10
    np.testing.assert_allclose(model.predict(x,*model.ridge(x,x,w)),model.motion.ridge(x,x,w,x))


def test_development(monkeypatch):
    import tempfile
    import t05
    import t05_summary as summary
    tmp = tempfile.TemporaryDirectory(dir=data.LOCAL)
    root = Path(tmp.name)
    (root/"batch").mkdir()
    monkeypatch.setattr(t05,"BATCH",root/"batch")
    monkeypatch.setattr(summary,"LOCAL",root)
    monkeypatch.setattr(summary,"OUT",root)
    roster,m,manifest = data.identities()
    tab = pd.read_parquet(data.DEV/'locked.parquet')
    design = dict(np.load(data.DEV/'design.npz'))
    assert tab.part.eq('dev').all()
    params = dict(ab=np.array([0.,5.]))
    for clock in ['source','pub']:
        for h in model.HORIZONS:
            for name,n in [('H',80),('U',96)]:
                key = clock+h+name
                params[key+'norm'] = np.array([np.zeros(n),np.ones(n)])
                params[key+'coef'] = np.ones((n+1,len(model.Y)))
    items = []
    for k in [1,2]:
        r = roster[k]
        d = data.project(r,manifest,False)
        x = data.supports(d,r)
        items.append(data.histories(r,d,x))
        assert x[['t','family','status','labels']].equals(m[m.key==k][['t','family','status','labels']].reset_index(drop=True))
        out = {}
        g,past,future = model.score(d,r,x,params,out.__setitem__)
        old = tab[tab.key.eq(k)&tab.family.isin(g.family)]
        np.testing.assert_array_equal(g.t,old.t)
        np.testing.assert_allclose(past,design['past'][old.index])
        np.testing.assert_allclose(future,design['future'][old.index])
        for kind in ['drive','motion']:
            scores(out[kind].assign(unit='A'),kind=='drive')
        for name in ['diff','motor']:
            if name in out:
                assert len(list(contrasts(out[name].assign(unit='A'),name)))>=3
    assert len(list(data.pairs(items)))==1
    assert not t05.process(r,d,"A",[],params)
    d["tas"]["true_airspeed_m_s"] = np.nan
    assert not t05.process(r,d,"B",[],params)
    summary.summarize()
    assert pd.read_csv(root/"motion_units.csv").unit.eq("A").all()
    tmp.cleanup()


def test_strict():
    roster,_,manifest = data.identities()
    expected = pd.read_csv('logs/t01_1224/dev_distance.csv')
    found = []
    for r in roster.values():
        if r['part']!='dev' or r['flight_date'] not in set(expected.date):
            continue
        k = r['key']
        d = data.data.read(k,'h p w q tas m s vert')
        if not len(d['h']):
            continue
        d['state'] = data.pq.read_table(data.BASE/'samples_train.parquet',columns=data.FIELDS,
            filters=[('flight_id','=',r['flight_id']),('state_publication_us','>=',r['start_us']),
                     ('state_publication_us','<=',r['end_us'])],use_threads=False).to_pandas()
        rows = data.level.describe(k,d)
        assert all(x['complete'] for x in rows)
        found.extend((r['flight_date'],x['beats'],round(x['seconds'],6)) for x in rows)
    assert len(found)==38
    assert sorted(found)==sorted(zip(expected.date,expected.beats,expected.seconds.round(6)))
