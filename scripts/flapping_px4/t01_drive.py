"""Segment-reset E1 timing check and encoder-source diagnostics on frozen events."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from t01_native import digest
from t01_observations import save
from t01_support import e1, tape


def drive(root, public):
    audit = pd.read_parquet(root/'index/audit.parquet')
    supports = pd.read_parquet(root/'index/supports.parquet')
    valid = supports[supports.status.eq('ok')]
    changes, diagnostics = [], []
    for key in audit.key[audit.part.eq('dev')]:
        sub = root/str(key)
        s = pd.read_parquet(sub/'state.parquet')
        native = tape(*[pd.read_parquet(sub/(topic+'.parquet')) for topic in ['m', 's']])
        nt, _, age = native
        for segment, g in s[s.segment_id >= 0].groupby('segment_id'):
            lo, hi = g.state_measurement_us.iloc[0], g.state_publication_us.iloc[-1]
            mask = (nt >= lo) & (nt < hi) & (age <= 160000)
            if len(g) > 1 and mask.sum() >= 2:
                changes.extend(dict(key=key, segment=segment, **e) for e in e1(tuple(x[mask] for x in native)))
        g = valid[valid.key.eq(key)].copy()
        if not len(g):
            continue
        encoder = pd.read_parquet(sub/'e.parquet')
        freq = pd.read_parquet(sub/'f.parquet')
        l, r = g.score.to_numpy(), g.stop.to_numpy()
        turns = np.interp(np.r_[l, r], encoder.timestamp_us, encoder.total_count)
        g['cycles'] = (turns[len(g):]-turns[:len(g)])/(4096*g.ratio)
        g['df'] = np.interp(r, freq.timestamp_us, freq.frequency_hz)-np.interp(l, freq.timestamp_us, freq.frequency_hz)
        g['excess'] = g.cycles-(r-l)*g.f/1e6
        g['circular'] = np.angle(np.exp(2j*np.pi*g.excess))
        diagnostics.append(g)
    path = root/'detail/segmented.parquet'
    events = pd.DataFrame(changes)
    with path.open('xb') as f:
        events.to_parquet(f, index=False)
    results = []
    combined = pd.concat(diagnostics)
    for family, g in combined.groupby('family'):
        small = g[g.labels == 'small']
        motor = g[g.labels.str.contains('motor[+-]')]
        signed = motor.df*np.sign(motor.motor_mean)
        lim = small.df.abs().quantile(.9)
        resolved = signed[signed.abs() > lim]
        results.append(dict(family=family, n=len(g), background=len(small), motor=len(motor),
                            flights=motor.key.nunique(), days=motor.date.nunique(),
                            withdrawn=motor.withdraw.sum(), same=(signed > 0).sum(), df90=lim,
                            resolved=len(resolved), resolved_same=(resolved > 0).sum(),
                            excess90=small.excess.abs().quantile(.9), circular90=small.circular.abs().quantile(.9)))
    save(pd.DataFrame(results), public/'drive.csv')
    print('segmented', len(events), digest(path), events.groupby('channel').size().tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('public', type=Path)
    args = parser.parse_args()
    drive(args.root, args.public)
