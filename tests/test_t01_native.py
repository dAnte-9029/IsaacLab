"""T01 selective reader, causal decisions, and optional server artifact checks."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/flapping_px4'))
from t01_native import STATE, digest, read
from t01_observations import weighted
from t01_pairs import match
from t01_support import candidates, event, fresh, greedy, supports, tape


def test_projection_and_days(tmp_path):
    path = tmp_path/'samples_train.parquet'
    pd.DataFrame(dict(flight_id=['a', 'b', 'a', 'a'], t=[1, 2, 3, 4], x=[4, 5, 6, 7],
                      target_bad=[0]*4)).to_parquet(path)
    row = dict(split='train', part='dev', flight_date='2026-09-13', sampling_group='main_50hz',
               flight_id='a', start_us=1, end_us=3)
    assert read(path, row, 't', ['x']).x.tolist() == [4, 6]
    for change in [dict(split='test'), dict(flight_date='2026-10-10'), dict(flight_date='2026-09-27'),
                   dict(flight_date='2026-09-29', part='review')]:
        with pytest.raises(ValueError):
            read(path, {**row, **change}, 't', ['x'])
    with pytest.raises(ValueError):
        read(path, row, 't', ['target_bad'])


def test_zoh_and_endpoints():
    m = pd.DataFrame({'timestamp_us': [0, 50000, 150000], 'control[0]': [.5, .6, .9]})
    s = pd.DataFrame({'timestamp_us': [10000, 100000], **{f'control[{i}]': [0., 0.] for i in range(3)}})
    data = tape(m, s)
    assert not fresh(data, np.array([0]), np.array([50000]))[0]
    assert fresh(data, np.array([10000]), np.array([150000]))[0]
    e = event(data, 10000, 150000)
    assert e['motor_rms'] == pytest.approx(.1*np.sqrt(10/14))
    assert e['motor_sustained_us'] == 100000
    assert e['labels'] == 'motor+'
    assert list(greedy([0, 10, 11], [10, 15, 20])) == [0, 2]
    assert weighted(np.array([0, 1, 4]), np.array([0., 2., 8.]), np.array([1]), np.array([3])) == 4


def test_future_blinding():
    t = np.arange(0, 1600001, 20000)
    s = pd.DataFrame(0., index=range(len(t)), columns=STATE)
    s[STATE[0]], s[STATE[3]], s[STATE[10]], s[STATE[11]] = 8., 1., 3.6, .5
    s = s.assign(state_measurement_us=t, state_publication_us=t, segment_id=0, nav_state=3,
                 valid_status=True, valid_frequency=True, valid_encoder=True, failsafe=False,
                 support_start_us=t, support_end_us=t)
    native = t, s[STATE[11:]].to_numpy(), t*0

    def first(frame):
        a, o, _, x = candidates(frame)
        rows = supports(dict(state=frame, h=pd.DataFrame(columns=["timestamp_us"])), dict(end_us=t[-1]), native, a[:1], o[:1])
        select = next(y for y in rows if y['family'] == '500')
        act = event(native, select['t'], select['stop'])
        meta = pd.DataFrame([dict(part='dev', status=select['status'], context=True, hardware='board',
                                  ratio=7.909, firmware='fw', phase='relative', date='2026-09-13',
                                  controller='ctrl', key=i, match_key=str(i), t=select['t'], labels=act['labels'])
                             for i in [0, 1]])
        hist = np.dstack((np.repeat(x[:1], 2, axis=0), np.zeros((2, 26, 4))))
        return select, act, list(match(meta, hist, [native, native]))

    before = first(s)
    assert before[2][0]['quiet']
    s.loc[t > 500000, STATE[:3]+STATE[7:11]] = 100.
    assert first(s) == before


@pytest.mark.skipif('T01_DATA' not in os.environ, reason='local detailed index only')
def test_server():
    root = Path(os.environ['T01_DATA'])
    public = Path('docs/audits/2026-12-26-t01-r03')
    for row in pd.read_csv(public/'files.csv').itertuples():
        assert digest(root/row.path) == row.sha256
        assert pq.ParquetFile(root/row.path).metadata.num_rows == row.rows
    rows = pd.read_parquet(root/'index/supports.parquet')
    audit = pd.read_parquet(root/'index/audit.parquet')
    assert (audit.part == 'review').sum() == 12
    assert audit.hall.gt(0).sum() == 44
    legacy = pd.read_parquet(root/'index/legacy.parquet')
    baseline = pd.read_csv('scripts/flapping_px4/t01_days.csv')
    for day in baseline[baseline.partition == 'dev'].itertuples():
        g = legacy[legacy.date == f'2026-09-{day.day:02d}']
        assert (g.key.nunique(), len(g), g.labels.str.contains('diff[+-]').sum(), g.labels.eq('small').sum()) == (
            day.work_E2_flights, day.work_nonoverlap, day.work_diff, day.work_small)
    assert digest(root/'detail/segmented.parquet') == '2922a5096ea828670317b365579d8457099321679267f53e1fa5fe3aaf585ed2'
    assert set(rows.key).isdisjoint(audit.key[audit.part == 'review'])
    assert rows.match_key.is_unique
    details = pd.concat(pd.read_parquet(f) for f in (root/'detail').glob('*.parquet') if f.name != 'segmented.parquet')
    assert sorted(rows.match_key) == sorted(details.match_key)
    assert set(rows.match_key[rows.status == 'ok']) == set(pd.read_parquet(root/'index/delta.parquet').match_key)
    for _, g in rows.groupby(['family', 'key']):
        assert (g.start.iloc[1:].values > g.support.iloc[:-1].values).all()
    funnel = pd.read_csv(public/'funnel.csv')
    for row in funnel[funnel.stage == 'quality'].itertuples():
        valid = rows[(rows.family == row.family) & (rows.status == 'ok')]
        assert (len(valid), valid.key.nunique(), valid.date.nunique()) == (row.n, row.flights, row.days)
    pairs = pd.read_parquet(root/'index/pairs.parquet')
    assert set(pairs.a) | set(pairs.b) <= set(rows.match_key[rows.context & (rows.status == 'ok')])
    assert (pairs.key_a != pairs.key_b).all()
    for key in audit.key[audit.part == 'review']:
        assert not (root/str(key)/'state.parquet').exists()
        assert not (root/str(key)/'legacy.parquet').exists()
