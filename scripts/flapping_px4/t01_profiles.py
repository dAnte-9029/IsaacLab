"""Fixed 500 ms cohort diagnostics. Run after support and matching are frozen."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from t01_observations import save, totals, weighted
from t01_support import timed


def boundaries(root, audit):
    for key in audit.loc[audit.flight_date.eq('2026-09-13'), 'key']:
        sub = root/str(key)
        hall = pd.read_parquet(sub/'h.parquet').timestamp_us.to_numpy()
        marks = hall[(hall >= 98734722) & (hall <= 104517960)]
        if len(marks) != 22 or not np.array_equal(marks[[0, 9, 13, 21]],
                                                  [98734722, 101235984, 102329192, 104517960]):
            continue
        s = pd.read_parquet(sub/'state.parquet')
        s = s[s.state_publication_us.between(98000000, 105000000)]
        t = s.state_publication_us.to_numpy()
        air = pd.read_parquet(sub/'tas.parquet')
        tas = timed(air, ['true_airspeed_m_s'], t, 200000).ravel()
        ground = np.hypot(s.velocity_ned_m_s_x, s.velocity_ned_m_s_y).to_numpy()
        return pd.DataFrame(dict(boundary=['A_middle', 'middle_B'], **{
            k: np.diff(weighted(t, v, marks[:-1], marks[1:]))[[8, 12]]
            for k, v in [('tas_jump', tas), ('ground_jump', ground)]}))
    raise ValueError('unverified bridge')


def profiles(root, public):
    events = pd.read_parquet(root/'detail/events.parquet')
    history = np.load(root/'index/history.npy')
    good = events[events.status == 'ok'].copy()
    e1 = pd.read_parquet(root/'index/e1.parquet')
    audit = pd.read_parquet(root/'index/audit.parquet')
    save(boundaries(root, audit), public/'boundaries.csv')
    records = []
    for key, g in good.groupby('key'):
        s = pd.read_parquet(root/str(key)/'state.parquet')
        t = s.state_publication_us.to_numpy()
        start = g.t.to_numpy()
        changes = e1[e1.key == key]
        for j in range(4):
            ts = changes[changes.channel == j].t.to_numpy()
            g['e1_'+str(j)] = ts.searchsorted(start+500000)-ts.searchsorted(start)
        for j, axis in enumerate('pqr'):
            rate = s['angular_velocity_body_rad_s_'+'xyz'[j]].to_numpy()
            g[axis+'_pre'] = history[g.index, -1, 7+j]-history[g.index, 0, 7+j]
            for ms in (100, 200, 500):
                g[axis+str(ms)] = np.interp(start+1000*ms, t, rate)-np.interp(start, t, rate)
        records.append(g)
    all_rows = pd.concat(records)
    groups = []
    for label in sorted(set(all_rows.labels.str.split('|').explode())):
        g = all_rows[all_rows.labels.str.split('|').map(lambda labels: label in labels)]
        metrics = [k for k in g if k.endswith(('_rms', '_pre', '_mean')) or k.startswith('e1_')]
        metrics.extend(axis+str(ms) for axis in 'pqr' for ms in [100, 200, 500])
        groups.append(dict(label=label, **totals(g), **g[metrics].median().to_dict()))
    save(pd.DataFrame(groups), public/'profiles.csv')
    pairs = pd.read_parquet(root/'index/pairs.parquet')
    metrics = ['dv', 'dw', 'pre_p', 'pre_q', 'pre_r', 'reference_gap', 'tas_gap']
    metrics += [k for k in pairs if k.endswith(('_history', '_rms'))]
    save(pairs[metrics].abs().quantile([.5, .9]).rename_axis('quantile').reset_index(), public/'pre.csv')
    drift = pd.read_parquet(root/'detail/drift.parquet')
    save(drift.groupby(['family', 'failure']).size().reset_index(name='n'), public/'breaks.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('public', type=Path)
    args = parser.parse_args()
    profiles(args.root, args.public)
