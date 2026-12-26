"""Same 1 s motor group, extend command tape without refitting."""
import numpy as np
import pandas as pd
from t02_data import OUT,TMP,read,s,save
from t02_prepare import prepare
import t02_drive as drive
from t02_stats import score

if __name__=='__main__':
    df = pd.read_parquet(TMP/'locked.parquet')
    main = df[(df.family=='1000') & (df.labels.str.contains('motor[+-]')|df.labels.eq('small'))].copy()
    main['stop'] += 1000000
    main['family'] = '1000at2000'
    drive.params = pd.read_csv(OUT/'folds.csv').set_index('day')
    pieces = []
    for k,g in main.groupby('key'):
        d = read(k,'m s')
        ok = (g.stop<=g.available_until)&s.fresh(s.tape(d['m'],d['s']),g.t.values,g.stop.values)
        if not ok.any():
            continue
        x,m,*_ = prepare(g[ok])
        drive.design = dict(motor=m)
        x = x[x.available]
        for a,b in zip(drive.predict(x.copy(),False),drive.predict(x.copy(),True)):
            assert np.array_equal(a.t,b.t)
            pieces.append(pd.concat([a,b.filter(regex='^D2')],axis=1))
    ext = pd.concat(pieces,ignore_index=True)
    ext.to_parquet(TMP/'extension.parquet')
    old = pd.read_parquet(TMP/'calibrated.parquet')
    common = old.merge(ext[['key','t','clock']],on=['key','t','clock'])
    common = common[common.family.eq('1000')].assign(family='1000at1000')
    assert len(common)==len(ext)
    score(pd.concat([common,ext],ignore_index=True),True,'extension')
