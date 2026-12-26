"""Development-only event and drift supports. No prediction or model evaluation."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import t01_contract as c
from t01_native import STATE

CHANNELS = ['motor', 'common', 'diff', 'rudder']
US = 1000000
H = 500000
POINTS = [(8.70, 3.60248382), (9.25, 3.76243007)]


def tape(m, s):
    t = np.union1d(m.timestamp_us, s.timestamp_us).astype('i8')
    values, ages = [], []
    for d, n in [(m, 1), (s, 3)]:
        clock = d.timestamp_us.to_numpy()
        ix = clock.searchsorted(t, 'right') - 1
        values.append(d[[f'control[{i}]' for i in range(n)]].to_numpy()[ix.clip(0)])
        ages.append(np.where(ix < 0, 10**12, t - clock[ix]))
    return t, np.column_stack(values).astype(float), np.maximum(*ages)


def clean(bad, a, b):
    prefix = np.r_[0, np.cumsum(bad)]
    return prefix[b+1] == prefix[a]


def fresh(native, t, stop, legacy=False):
    nt, u, age = native
    a = nt.searchsorted(t, 'right') - 1
    b = nt.searchsorted(stop) - 1
    invalid = ~np.isfinite(u).all(1) | (age > 160000)
    if not legacy:
        invalid |= (u[:, 0] < 0) | (abs(u) > 1).any(1)
        # A new update must not hide an expired hold.
        gaps = np.r_[False, np.diff(nt) + age[:-1] > 160000]
        valid = clean(gaps, a.clip(0)+1, b.clip(0))
    else:
        valid = True
    return valid & (a >= 0) & clean(invalid, a.clip(0), b.clip(0)) & (stop-nt[b]+age[b] <= 160000)


def greedy(start, end):
    bound = -1
    for j, (a, b) in enumerate(zip(start, end)):
        if a > bound:
            yield j
            bound = b


def candidates(s, legacy=None, native=None):
    t = s.state_measurement_us.to_numpy()
    pub = s.state_publication_us.to_numpy()
    seg = s.segment_id.to_numpy()
    mode = s.nav_state.to_numpy()
    if legacy is None:
        o = np.flatnonzero((pub >= pub[0]+H) & (mode == 3))
        a = pub.searchsorted(pub[o]-H, 'right')-1
        clock = pub
    else:
        a, o = legacy.start_sample.to_numpy(), legacy.origin_sample.to_numpy()
        clock = t
        if not np.array_equal(pub[o], legacy.decision_us):
            raise ValueError('origin')
    ok = (seg[a] >= 0) & (seg[a] == seg[o]) & (mode[o] == 3)
    ok &= clean(~s.valid_frequency | ~s.valid_status | s.failsafe.astype(bool) | (mode != 3), a, o)
    if legacy is not None:
        last = s.groupby('segment_id').state_publication_us.transform('max').to_numpy()
        ok &= (pub[o]+H <= last[o]) & fresh(native, pub[o], pub[o]+H, True)
    a, o = a[ok], o[ok]
    grid = clock.searchsorted(clock[o, None] + np.arange(-H, 1, 20000), 'right')-1
    if (grid[:, 0] < a).any():
        raise ValueError('history')
    x = s[STATE].to_numpy()[grid]
    x[:, :, 3:7] /= np.linalg.norm(x[:, :, 3:7], axis=2, keepdims=True)
    rot = Rotation.from_quat(x[:, :, [4, 5, 6, 3]].reshape(-1, 4)) if len(x) else None
    if len(x):
        angles = rot.as_euler('xyz', degrees=True).reshape(len(o), -1, 3)
        front = rot.inv().apply(x[:, :, :3].reshape(-1, 3))[:, 0].reshape(len(o), -1)
        v = np.linalg.norm(x[:, :, :3], axis=2)
        w = np.linalg.norm(x[:, :, 7:10], axis=2)
        near = (x[:, :, 11] >= .98) | (x[:, :, 11] <= .02) | (abs(x[:, :, 12:]) >= .98).any(2)
        keep = ((v.min(1) >= 4) & (v.max(1) <= 12) & (front.min(1) >= 3)
                & (x[:, :, 10].min(1) >= 2.5) & (x[:, :, 10].max(1) <= 5.5)
                & (abs(angles[:, :, :2]).max((1, 2)) <= 25) & (near.mean(1) <= .05)
                & ((w**2).mean(1) <= 1.2**2) & (w[:, -1] <= 1.2) & (abs(x[:, :, 2]).max(1) <= 2))
    else:
        keep = np.zeros(0, bool)
    stop = np.maximum(pub[o]+H, legacy.support_end_us.to_numpy()[ok]) if legacy is not None else pub[o]+H
    return a[keep], o[keep], stop[keep], x[keep]


def timed(frame, fields, grid, limit):
    ts = frame.timestamp_us.to_numpy()
    j = ts.searchsorted(grid, 'right')-1
    x = frame[fields].to_numpy(dtype=float)[j]
    x[(j < 0) | (grid-ts[j] > limit)] = np.nan
    return x


def context(d, t):
    grid = t[:, None] + np.arange(-H, 1, 20000)
    air = timed(d['tas'], ['true_airspeed_m_s', 'airspeed_source'], grid, 200000)
    tas = air[:, :, 0]
    tas[~np.isin(air[:, :, 1], [1, 2, 3]) | (tas <= 0)] = np.nan
    return np.dstack((tas, timed(d['ref'], ['roll', 'pitch', 'yaw'], grid, 50000)))


def event(native, t, end):
    x = c.classify(*native[:2], t, end)
    row = dict(labels='|'.join(x.pop('labels')))
    for field, arr in x.items():
        names = ['left', 'right'] if field == 'side_rms' else CHANNELS
        row.update({name+'_'+field: value for name, value in zip(names, arr)})
    nt, u, _ = native
    motor = u[nt.searchsorted(t, 'right')-1:nt.searchsorted(end), 0]
    active = abs(motor-motor[0]) >= .05
    row['withdraw'] = bool((active[:-1] & ~active[1:]).any())
    return row


def e1(native):
    nt, u, _ = native
    for j, threshold in enumerate([.02, .05, .05, .02]):
        anchor, last = u[0, j], nt[0]
        for t, v in zip(nt, u[:, j]):
            if t-last >= 100000 and abs(v-anchor) >= threshold:
                yield dict(t=t, channel=j, delta=v-anchor)
                anchor, last = v, t


def diagnostics(d, r):
    rec = {k: r[k] for k in ('key', 'part', 'flight_date', 'flight_index', 'start_us', 'end_us',
                              'controller', 'hardware', 'firmware', 'transmission_ratio', 'changes', 'wing')}
    for k, frame in d.items():
        if 'timestamp_us' not in frame or not len(frame):
            continue
        ts = frame.timestamp_us.to_numpy().astype('i8')
        rec[k+'_dt'], rec[k+'_gap'] = np.median(np.diff(ts)), np.diff(ts).max()
        if 'timestamp_sample_us' in frame and frame.timestamp_sample_us.min() > 0:
            delay = ts-frame.timestamp_sample_us.to_numpy()
            rec[k+'_delay'], rec[k+'_delay95'] = np.percentile(delay, [50, 95])
    src = d['tas'].airspeed_source
    rec.update(hall=len(d['h']), device=d['e'].device_id.nunique(), source=src.iloc[0],
               switches=(src.diff().abs() > 0).sum(), modes=str(sorted(d['status'].nav_state.unique().tolist())))
    nt, u, age = tape(d['m'], d['s'])
    out = d['out']
    ix = nt.searchsorted(out.timestamp_us, 'right')-1
    expected = u[ix]*[800, -600, 600, -500]+[1100, 1600, 1600, 1300]
    pwm = out[['pwm3', 'pwm1', 'pwm2', 'pwm5']].to_numpy()
    for j, name in enumerate(['motor', 'left', 'right', 'rudder']):
        rec[name+'_pwm_mae'] = np.nanmean(abs(expected[ix >= 0, j]-pwm[ix >= 0, j]))
        rec[name+'_lo'], rec[name+'_hi'] = np.nanmin(u[:, j]), np.nanmax(u[:, j])
    if r['part'] == 'dev':
        s = d['state']
        for k in ['encoder', 'frequency', 'attitude', 'rate', 'motor', 'servo']:
            rec[k+'_age95'] = s[k+'_age_us'].quantile(.95)
        for k in ['p', 'q']:
            rec[k+'_resets'] = (d[k].filter(regex='reset_counter|ref_timestamp').diff().abs() > 0).any(axis=1).sum()
        rec.update(back=(d['e'].total_count.diff() < 0).sum(), phase_max=d['phase'].phase_unwrapped_rad.max(),
                   phase_valid=d['phase'].phase_valid.mean(), freq_ok=s.valid_frequency.sum())
    return rec

def supports(d, r, native, a, o):
    s = d['state']
    pub = s.state_publication_us.to_numpy()
    t = pub[o]
    start = s.support_start_us.to_numpy()[a]
    # End of the first contiguous record, independent of any speed or attitude outcome.
    seg = s.segment_id.to_numpy()
    edges = np.r_[np.flatnonzero(np.diff(seg) != 0)+1, len(s)]
    modes = np.r_[np.flatnonzero((s.nav_state != 3) | ~s.valid_status | s.failsafe.astype(bool)), len(s)]
    limit = edges[edges.searchsorted(o, 'right')]
    mode = modes[modes.searchsorted(o, 'right')]
    failure = np.minimum(limit, mode)
    fail_time = np.r_[pub, r['end_us']][failure]
    reason = np.select([mode < limit, limit == len(s)], ['mode_status', 'end'], default='observation')
    h = d['h']
    ht = h.timestamp_us.to_numpy()
    families = {str(ms): (t, t+ms*1000, np.ones(len(t), bool)) for ms in [100, 200, 500, 1000, 2000, 3000, 4000, 5000]}
    if len(ht) >= 4:
        enc = d['e']
        cycles = np.interp(ht, enc.timestamp_us, enc.total_count)/(4096*r['transmission_ratio'])
        bad = ((np.diff(h.pulse_count.astype(float)) != 1) | (abs(np.diff(cycles)-1) > .12)
               | (np.diff(ht) < 180000) | (np.diff(ht) > 450000))
        j = ht.searchsorted(t)
        for n in [1, 2, 3]:
            k = np.minimum(j, len(ht)-n-1)
            families[f'b{n}'] = ht[k], ht[k+n], (k == j) & clean(bad, k, k+n-1)
    for family, (score, end, beat) in families.items():
        b = pub.searchsorted(end).clip(max=len(pub)-1)
        support = np.maximum(end, s.support_end_us.to_numpy()[b])
        cmd = fresh(native, t, end)
        obs = (pub[b] >= end) & (b < failure)
        drive = clean(~s.valid_encoder | ~s.valid_frequency, o, b)
        feasible = (end <= r['end_us']) & (score >= t)
        ids = np.flatnonzero(feasible)
        chosen = ids[list(greedy(start[ids], support[ids]))]
        for j in chosen:
            status = ('command' if not cmd[j] else reason[j] if not obs[j] else
                      'beat' if not beat[j] else 'ok')
            yield dict(family=family, candidates=len(ids), origin=o[j], t=t[j], start=start[j],
                       score=score[j], stop=end[j], support=support[j], command=cmd[j], observed=obs[j],
                       drive=drive[j], status=status, available_until=pub[failure[j]-1],
                       first_break=fail_time[j], cause=reason[j], segment=seg[o[j]], slot=j)


def motion(d, r, t):
    s = d['state']
    pub = s.state_publication_us.to_numpy()
    x = s[STATE].to_numpy()
    rot = Rotation.from_quat(x[:, [4, 5, 6, 3]])
    angles = np.unwrap(rot.as_euler('xyz'), axis=0)
    body = rot.inv().apply(x[:, :3])
    signals = dict(zip(['p', 'q', 'r'], x[:, 7:10].T))
    signals.update(roll=np.rad2deg(angles[:, 0]), pitch=np.rad2deg(angles[:, 1]),
                   course=np.rad2deg(np.unwrap(np.arctan2(x[:, 1], x[:, 0]))),
                   front=body[:, 0], side=body[:, 1], climb=-x[:, 2], height=-s.position_ned_m_z,
                   hz=x[:, 10], turns=s.encoder_total_count/(4096*r['transmission_ratio']))
    result = {k: np.interp(t, pub, v) for k, v in signals.items()}
    result['tas'] = timed(d['tas'], ['true_airspeed_m_s'], t, 200000).ravel()
    result['deriv'] = -timed(d['vert'], ['z_deriv'], t, 40000).ravel()
    return pd.DataFrame(result)


def analyze(sub):
    r = json.loads((sub/'info.json').read_text())
    d = {p.stem: pd.read_parquet(p) for p in sub.glob('*.parquet')}
    rec = diagnostics(d, r)
    common = dict(key=r['key'], date=r['flight_date'], part=r['part'], flight_index=r['flight_index'],
                  wing='unknown', version='E5', hall=bool(len(d['h'])), controller=r['controller'],
                  hardware=r['hardware'], firmware=r['firmware'], ratio=r['transmission_ratio'])
    native = tape(d['m'], d['s'])
    result = {'e1': pd.DataFrame(e1(native)).assign(**common)}
    if r['part'] == 'dev' and r['firmware_verified']:
        s = d['state']
        pub = s.state_publication_us.to_numpy()
        a, o, end, _ = candidates(s, d['legacy'], native)
        start = s.support_start_us.to_numpy()[a]
        old = [dict(t=pub[o[j]], start=start[j], support=end[j], **event(native, pub[o[j]], pub[o[j]]+H))
               for j in greedy(start, end)]
        result['legacy'] = pd.DataFrame(old).assign(**common)
        a, o, _, x = candidates(s)
        rows = pd.DataFrame(supports(d, r, native, a, o))
        if len(rows):
            ids = rows.slot.to_numpy()
            t = rows.t.to_numpy()
            ctx = context(d, t)
            tas, f = ctx[:, -1, 0], x[ids, -1, 10]
            rows = rows.assign(**common, tas=tas, f=f, context=np.isfinite(ctx).all((1, 2)),
                               strict=(tas >= 8) & (tas < 10) & (f >= 3) & (f < 4),
                               near=(tas >= 7) & (tas < 11) & (f >= 3) & (f < 4.5))
            for v, freq in POINTS:
                rows[f'dv{v}'], rows[f'df{v}'] = tas-v, f-freq
            rows['phase'] = 'hall' if common['hall'] else 'relative'
            if r['flight_date'] == '2026-09-15' and rec['phase_max'] < 2*np.pi:
                rows['phase'] = 'encoder_only'
            actions = [event(native, y.t, y.stop) if y.command else dict(labels='invalid')
                       for y in rows.itertuples()]
            rows = pd.concat([rows, pd.DataFrame(actions)], axis=1)
            rows['match_key'] = rows.key.astype(str)+'_'+rows.t.astype(str)+'_'+rows.family
            result['supports'] = rows.drop(columns='slot')
            main = rows.family == '500'
            result['history'] = np.concatenate((x[ids[main]], ctx[main]), axis=2)
            good = rows[rows.status == 'ok']
            delta = motion(d, r, good.stop.to_numpy()) - motion(d, r, good.score.to_numpy())
            delta.loc[~good.drive.to_numpy(), ['hz', 'turns']] = np.nan
            delta.loc[~good.context.to_numpy(), 'tas'] = np.nan
            result['delta'] = delta.assign(match_key=good.match_key.to_numpy())
    result['audit'] = pd.DataFrame([rec])
    return result


def run(root, out):
    counts = pd.read_csv(root/'counts.csv')
    if sorted(counts.key) != list(range(94)):
        raise ValueError('coverage')
    out.mkdir()
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(analyze, [root/str(i) for i in counts.key]))
    for name in ('audit', 'e1', 'legacy', 'supports', 'delta', 'history'):
        items = [x[name] for x in results if name in x]
        if name == 'history':
            np.save(out/'history.npy', np.concatenate(items))
        else:
            table = pd.concat(items, ignore_index=True)
            table.to_parquet(out/(name+'.parquet'), index=False)
            print(name, len(table))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
