"""Compare disjoint development starts using histories and native command tapes only."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import t01_contract as c
from t01_support import CHANNELS, H, tape

PRIMARY = np.array([.75, 15, .75, .5]+[.05]*4)
STRICT = np.array([.50, 10, .50, .30]+[.03]*4)


def rms(x, axis=0):
    return np.sqrt(np.mean(x*x, axis=axis))


def distance(x, y):
    diff = x-y
    dot = abs((x[:, :, 3:7]*y[:, :, 3:7]).sum(2)).clip(0, 1)
    dist = np.dstack((np.linalg.norm(diff[:, :, :3], axis=2), np.rad2deg(2*np.arccos(dot)),
                      np.linalg.norm(diff[:, :, 7:10], axis=2), abs(diff[:, :, 10:15])))
    return np.maximum(rms(dist, 1), dist[:, -1])


def coords(u):
    return np.column_stack((u[:, 0], *c.mix(u[:, 1], u[:, 2]), u[:, 3]))


def difference(first, second, ta, tb):
    times = np.unique(np.r_[0, *[t[(t > start) & (t < start+H)]-start
                                 for (t, _, _), start in [(first, ta), (second, tb)]]])
    a, b = [u[t.searchsorted(times+start, 'right')-1] for (t, u, _), start in [(first, ta), (second, tb)]]
    du = coords(a-b)
    weights = np.diff(np.r_[times, H])
    mean = np.average(du, weights=weights, axis=0)
    amp = np.sqrt(np.average(du**2, weights=weights, axis=0))
    span = np.array([c.longest(v, weights, lim) for v, lim in zip(du.T, c.LARGE)])
    power = (amp/c.LARGE)**2
    dom = ((power >= .65*power.sum()) & (amp >= c.LARGE) & (abs(mean) >= .6*amp) & (span >= 100000))
    return amp, mean, dom


def match(m, x, natives):
    if not (m.part == 'dev').all() or len(x) != len(m):
        raise ValueError('partition or history')
    valid = (m.status == 'ok') & m.context & m.hardware.ne('')
    ids = np.flatnonzero(valid)
    # Necessary initial bounds before exact trajectory distances.
    feature = x[ids, -1][:, [0, 1, 2, *range(7, 15)]] / .75
    feature[:, 6:] *= .75/np.array([.5]+[.05]*4)
    pairs = cKDTree(feature).query_pairs(1.000001, p=np.inf, output_type='ndarray')
    i, j = ids[pairs].T
    good = ((m.key.values[i] != m.key.values[j]) & (m.hardware.values[i] == m.hardware.values[j])
            & (abs(m.ratio.values[i]-m.ratio.values[j]) <= .001))
    i, j = i[good], j[good]
    errors = distance(x[i], x[j])
    for a, b, err in zip(i, j, errors):
        if (err > PRIMARY).any():
            continue
        left, right = m.iloc[a], m.iloc[b]
        dx = x[a]-x[b]
        trend = dx[-1]-dx[0]
        tas = max(abs(dx[-1, 15]), rms(dx[:, 15]))
        ref = max(np.linalg.norm(dx[-1, 16:]), rms(np.linalg.norm(dx[:, 16:], axis=1)))
        dv, dw = np.linalg.norm(trend[:3]), np.linalg.norm(trend[7:10])
        same = (left.controller == right.controller and left.firmware == right.firmware
                and left.phase == right.phase and left.date == right.date)
        comparable = same and max(tas, ref, dv, dw) <= .75
        strict = (err <= STRICT).all() and same and max(tas, ref, dv, dw) <= .5
        amp, mean, dom = difference(natives[left.key], natives[right.key], left.t, right.t)
        hist = coords(dx[:, 11:15])
        strong = amp >= 2*np.maximum(rms(hist), abs(hist[-1]))
        target = next((name for name, ok in zip(CHANNELS, dom & strong) if ok), 'none')
        rec = dict(a=left.match_key, b=right.match_key, day=left.date, key_a=left.key, key_b=right.key,
                   primary_extra=comparable, strict_extra=strict, strict=(err <= STRICT).all(),
                   score=rms(err/PRIMARY), target=target, quiet=(amp <= c.SMALL).all(),
                   context_same=same, tas_gap=tas, reference_gap=ref, dv=dv, dw=dw,
                   pre_p=trend[7], pre_q=trend[8], pre_r=trend[9], left=left.labels, right=right.labels)
        for k, name in enumerate(CHANNELS):
            rec[name+'_rms'], rec[name+'_mean'] = amp[k], mean[k]
            rec[name+'_history'] = rms(hist[:, k])
        for k, name in enumerate(['v', 'angle', 'rate', 'f', 'motor', 'left', 'right', 'rudder']):
            rec[name+'_distance'] = err[k]
        yield rec


def independent(pairs, group):
    used = set()
    for row in pairs[group].sort_values(['score', 'a', 'b']).itertuples():
        if not used.intersection([row.key_a, row.key_b]):
            used.update([row.key_a, row.key_b])
            yield row.Index


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    out = root/'index'
    rows = pd.read_parquet(out/'supports.parquet')
    main = rows[rows.family == '500'].reset_index(drop=True)
    native = {k: tape(*[pd.read_parquet(root/str(k)/(name+'.parquet')) for name in ['m', 's']])
              for k in main.key.unique()}
    pairs = pd.DataFrame(match(main, np.load(out/'history.npy'), native))
    for name in ['primary_extra', 'strict_extra']:
        pairs[name+'_independent'] = pairs.index.isin(list(independent(pairs, pairs[name] & pairs.target.ne('none'))))
    with (out/'pairs.parquet').open('xb') as f:
        pairs.to_parquet(f, index=False)
    print(len(pairs), pairs.groupby(['primary_extra', 'strict_extra', 'target']).size())
