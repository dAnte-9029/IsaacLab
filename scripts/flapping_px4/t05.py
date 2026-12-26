"""T05 R01. Run from repository root in env_isaaclab."""
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import t05_data as data
import t05_model as model
import t05_summary as summary
from t05_data import DEV,LOCAL,OUT,OPEN,n

LOCK = OUT/'lock.json'
WEIGHTS = LOCAL/'frozen.npz'
BATCH = LOCAL/'batch'
OLD = OUT.parent/'2026-12-26-t02'


def now():
    return datetime.now().astimezone().isoformat()


def code():
    folder = Path(__file__).parent
    files = [folder/('t05'+ext+'.py') for ext in ['','_data','_model','_level','_summary']]
    return {f.name:n.digest(f) for f in files+[OUT/'protocol.md',Path('tests/test_t05.py')]}


def development():
    roster,m,manifest = data.identities()
    tab = pd.read_parquet(DEV/'locked.parquet')
    obs = pd.read_parquet(DEV/'observation.parquet')
    design = dict(np.load(DEV/'design.npz'))
    for g in [tab,obs]:
        assert g.part.eq('dev').all() and g.key.nunique()==81 and g.date.nunique()==13
        assert all(roster[k]['part']=='dev' and roster[k]['flight_date']==date for k,date in zip(g.key,g.date))
    coverage = pd.read_csv(OLD/'coverage.csv').set_index('family')
    for h,g in tab.groupby('family'):
        assert len(g)==coverage.loc[h,'statusOK']
        for col in coverage.columns[:-1]:
            assert g[col].sum()==coverage.loc[h,col]
    assert design['past'].shape==(len(tab),80) and design['future'].shape==(len(tab),16)
    np.testing.assert_allclose(design['past'][:,8],tab.p0)
    for label,h,num,ctx in [('diff','500',905,905),('motor','1000',394,393)]:
        g = tab[tab.family.eq(h)&tab.labels.str.contains(label+'[+-]')]
        assert len(g)==num and g.context.sum()==ctx
    for name,source in [('drive','frozen_c1'),('motion','motion')]:
        x = pd.read_parquet(DEV/(source+'.parquet'))
        assert x.part.eq('dev').all()
        old = pd.read_csv(OLD/(name+'_daily.csv'))
        for h,label,ys,models in ([('1000','motor',['terminal','turn'],['D0','D1H','D1U'])] if name=='drive'
                                   else [('500','diff',summary.LAT,['H','U']),('1000','motor',summary.LONG,['H','U'])]):
            for (day,axis),g in x[x.family.eq(h)&x.labels.str.contains(label+'[+-]')].groupby(['date','clock']):
                for y in ys:
                    ref = old[old.day.eq(day)&old.clock.eq(axis)&old.h.eq(h)&old.group.eq(label)&old.y.eq(y)].iloc[0]
                    row,_ = summary.risk(g.assign(unit=g.key),models,y)
                    for col in models+['units','n']:
                        np.testing.assert_allclose(row[col],ref[col],rtol=1e-6)
    return tab,obs,design


def freeze():
    assert not LOCK.exists() and not OPEN.exists() and not WEIGHTS.exists()
    status = code()
    params,counts = model.fit(*development())
    with WEIGHTS.open('xb') as f:
        np.savez(f,**params)
    assert status==code()
    record = dict(time=now(),code=status,manifest=n.c.MANIFEST,days=n.c.DAYS,
                  dev=dict(days=13,assigned=82,eligibleFlights=81,drive=4153,diff=905,motor=394,
                           motion=counts),review=data.REVIEW,ab=params['ab'].tolist(),weights=n.digest(WEIGHTS))
    with LOCK.open('x') as f:
        json.dump(record,f,indent=2)


def process(r,d,unit,items,params):
    folder = BATCH/unit
    folder.mkdir()
    def save(name,g):
        with (folder/(name+'.parquet')).open('xb') as f:
            g.assign(unit=unit,date=r['flight_date']).to_parquet(f,index=False)
    errors = []
    try:
        rows = data.level.describe(r['key'],d)
        frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns='segment near87 near925 quiet complete pitch beats'.split())
        save('level',frame)
    except Exception:
        errors.append(traceback.format_exc())
    try:
        x = data.supports(d,r)
        save('supports',x)
        if len(x):
            items.append(data.histories(r,d,x))
            if x.status.eq('ok').any():
                model.score(d,r,x,params,save)
    except Exception:
        errors.append(traceback.format_exc())
    return errors


def review():
    locked = json.loads(LOCK.read_text())
    assert locked['code']==code() and n.digest(WEIGHTS)==locked['weights']
    params = dict(np.load(WEIGHTS))
    roster,_,manifest = data.identities()
    assert not BATCH.exists()
    with OPEN.open('x') as f:
        json.dump(dict(time=now(),lock=n.digest(LOCK)),f)
    BATCH.mkdir()
    for key in ['samples']+['native_'+n.TOPICS[k] for k in 'efhpqw']:
        name = key+'_train.parquet'
        assert n.digest(data.BASE/name)==manifest['artifact_sha256'][name]
    errors,items,coverage = [],[],[]
    for day in data.REVIEW:
        group = [r for r in roster.values() if r['flight_date']==day]
        for i,r in enumerate(group):
            unit = day[-2:]+chr(65+i)
            try:
                d = data.project(r,manifest,True)
                st = d['state']
                coverage.append(dict(unit=unit,date=day,rows=len(st),history=len(data.data.s.candidates(st)[0]),
                                     mode3=st.nav_state.eq(3).sum(),tas=r['key']!=86,
                                     hall=len(d['h']),ratio=r['transmission_ratio'],changes=r['changes'],
                                     config=1+sorted({a['controller'] for a in group}).index(r['controller']),
                                     firmware=1+sorted({a['firmware'] for a in group}).index(r['firmware'])))
                errors.extend(process(r,d,unit,items,params))
            except Exception:
                errors.append(traceback.format_exc())
    (LOCAL/'errors.txt').write_text('\n'.join(errors))
    summary.save(pd.DataFrame(coverage),'flights')
    summary.save(pd.DataFrame(data.pairs(items)),'pairs')
    with (LOCAL/'finished.json').open('x') as f:
        json.dump(dict(time=now(),errors=len(errors),flights=len(coverage)),f)
    print('finished',len(coverage),'errors',len(errors))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    {'check':development,'lock':freeze,'review':review,'summary':summary.summarize}[sys.argv[1]]()
