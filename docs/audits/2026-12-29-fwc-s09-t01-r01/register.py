"""Metadata gate. No C7 observe/cache or C8 prepare."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '2026-12-29-fwc-s07-t01-r01'))
import archive as ar
from archive import np, pd

ROOT = Path('logs/t01_r03')
MASK = Path.home() / 'Research/PteraSoftware/research/UVLM_S05_T01/private/R01/lock.csv'
CLOCKS = 't start stop support'.split()


def select(s, z):
    assert z.index.is_unique and s.index.is_unique and not z.isna().any().any()
    assert z.hold.dtype == bool and z.groupby('key').hold.nunique().max() == 1
    assert s.sort_index().equals(z[s.columns].sort_index())
    assert z[z.hold].key.nunique() == 6 and z[z.hold].day.nunique() == 6
    work = z[~z.hold].copy()
    assert ar.counts(work) == (50, 17, 6)
    assert work.groupby('day').size().tolist() == [10, 4, 10, 10, 8, 8]
    assert work.groupby('day').key.nunique().tolist() == [2, 1, 4, 3, 2, 5]
    return work


def prefix(key, fields):
    # Only the anonymous header, before firmware/hardware/parameters.
    with (ROOT/str(key)/'info.json').open('rb', buffering=0) as f:
        header = bytearray()
        while not header.endswith(b', "firmware"'):
            c = f.read(1)
            assert c and len(header) < 512
            header.extend(c)
    return [json.loads(header[:-len(b', "firmware"')]+b'}')[k] for k in fields]


def register():
    s = ar.register()
    assert ar.counts(s) == (87, 29, 6)
    s = s.query("role == 'unused'").copy()
    assert ar.counts(s) == (65, 23, 6)
    z = pd.read_csv(MASK, usecols=['i', *s.columns, *CLOCKS, 'hold'], index_col='i')
    work = select(s, z)
    w = ar.metadata(s.loc[work.index].copy())
    assert np.array_equal(w[CLOCKS], work[CLOCKS])
    assert not w.duplicated(['key', 't']).any()
    fields = 'key part flight_date flight_index start_us end_us'.split()
    audit = pd.read_parquet(ROOT/'index/audit.parquet', columns=fields+['transmission_ratio'],
                            filters=[('key', 'in', list(w.key.unique()))])
    assert len(audit) == 17 and audit.key.is_unique
    assert not audit.duplicated(['flight_date','flight_index','start_us','end_us']).any()
    for _, row in audit.iterrows():
        assert row[fields].tolist() == prefix(row.key, fields)
        g = w[w.key == row.key]
        assert row.part == 'dev' and g.day.eq(row.flight_date).all()
        assert row.start_us <= g.start.min() and row.end_us >= g.support.max()
        assert g.ratio.eq(row.transmission_ratio).all()
    print('duplicate day/index rows', audit.duplicated(['flight_date','flight_index'],keep=False).sum())
    print('bridge flight slots', ((w.day=='2026-09-13') & (w.flight==4)).sum())
    return w, ar.slots(w)
