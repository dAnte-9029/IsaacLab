"""T01 aggregate-only exports. The detailed tables stay under logs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from t01_native import digest
from t01_support import CHANNELS, POINTS


def save(df, path):
    with path.open('x') as stream:
        df.to_csv(stream, index=False, float_format='%.8g')


def bridge(root, audit):
    ticks = [98734722, 101235984, 102329192, 104517960]
    possible = audit[audit.flight_date == '2026-09-13']
    matches = []
    for k in possible.key:
        h = pd.read_parquet(root/str(k)/'h.parquet')
        if set(ticks) <= set(h.timestamp_us):
            matches.append(k)
    if len(matches) != 1:
        raise ValueError('bridge identity')
    sub = root/str(matches[0])
    frames = {p.stem: pd.read_parquet(p) for p in sub.glob('*.parquet')}
    h = frames['h']
    enc = frames['e']
    s = frames['state']
    for name, l, r in zip(['A', 'middle', 'B', 'all'], ticks[:3]+ticks[:1], ticks[1:]+ticks[-1:]):
        marks = h[h.timestamp_us.between(l, r)]
        t = marks.timestamp_us.to_numpy()
        cycles = np.interp(t, enc.timestamp_us, enc.total_count)/(4096*audit.loc[matches[0], 'transmission_ratio'])
        rec = dict(block=name, duration_us=r-l, beats=len(t)-1,
                   misses=(np.diff(marks.pulse_count) != 1).sum(), turns=np.ptp(cycles),
                   min_turns=np.diff(cycles).min(), max_turns=np.diff(cycles).max())
        for key in ['m', 's', 'e', 'f', 'phase', 'q', 'w', 'p', 'status', 'tas', 'ref']:
            frame = frames[key]
            ts = frame.timestamp_us.to_numpy()
            g = frame.iloc[ts.searchsorted(l, 'right')-1:ts.searchsorted(r)+1]
            rec[key+'_max_gap_us'] = g.timestamp_us.diff().max()
            if key in ('p', 'q'):
                rec[key+'_resets'] = g.filter(regex='reset_counter|ref_timestamp').nunique().gt(1).sum()
            if key == 'e':
                rec['back'] = (g.total_count.diff() < 0).sum()
            if key == 'phase':
                rec['wraps'] = (g.phase_unwrapped_rad.diff() < -3).sum()
                rec['phase_invalid'] = (~g.phase_valid.astype(bool)).sum()
            if key == 'status':
                rec['non_auto'] = (g.nav_state != 3).sum()
        part = s[s.state_publication_us.between(l, r)]
        rec['position_rows'] = len(part)
        rec['segments'] = part.segment_id.nunique()
        rec['bad'] = ((part.segment_id < 0) | part.review | ~part.valid_frequency | ~part.valid_encoder).sum()
        yield rec


def weighted(t, values, start, end):
    """Trapezoidal mean with exact piecewise-linear boundary values."""
    dt = np.diff(t)
    areas = np.r_[0, np.cumsum(dt*(values[1:]+values[:-1])/2)]

    def primitive(at):
        i = t.searchsorted(at, 'right')-1
        return areas[i]+(at-t[i])*(values[i]+np.interp(at, t, values))/2

    return (primitive(end)-primitive(start))/(end-start)


def enrich(root, rows):
    frames = []
    for key, g in rows.groupby('key'):
        g = g.copy()
        sub = root/str(key)
        s = pd.read_parquet(sub/'state.parquet')
        t = s.state_publication_us.to_numpy()
        enc = pd.read_parquet(sub/'e.parquet')
        status = pd.read_parquet(sub/'status.parquet')
        mode = status.timestamp_us[(status.nav_state != 3) | status.failsafe.astype(bool)].to_numpy()
        ix = mode.searchsorted(g.t, 'right')
        mode_at = np.r_[mode, np.inf][ix]
        g['first_mode_us'] = np.where(mode_at <= g.stop, mode_at, np.nan)
        g['first_quality_us'] = g.first_break.where((g.available_until < g.stop) & g.cause.ne('mode_status'))
        for topic in ['m', 's']:
            stream = pd.read_parquet(sub/(topic+'.parquet'))
            ts = stream.timestamp_us.to_numpy()
            lost = ts[:-1][np.diff(ts) > 160000]+160000
            fail = np.r_[lost, ts[-1]+160000, np.inf]
            at = fail[fail.searchsorted(g.t)]
            g[topic+'_expiry'] = np.where(at < g.stop, at, np.nan)
        reason = g[['first_mode_us', 'first_quality_us', 'm_expiry', 's_expiry']]
        g['failure_us'] = reason.min(axis=1)
        g['failure'] = np.where(g.failure_us.isna(), g.status, reason.fillna(np.inf).idxmin(axis=1))
        g['observed_s'] = np.maximum(0, np.minimum(g.available_until, g.stop)-g.t)/1e6
        g['motor_change'] = g.motor_rms >= .05
        beats = g.family.str.startswith('b') & g.status.eq('ok')
        l, r = g.loc[beats, 'score'].to_numpy(), g.loc[beats, 'stop'].to_numpy()
        for name, values in [('hz', s.flap_frequency_hz), ('climb', -s.velocity_ned_m_s_z),
                             ('q', s.angular_velocity_body_rad_s_y)]:
            g.loc[beats, name+'_beat_mean'] = weighted(t, values.to_numpy(), l, r)
        for name, at in [('start', g.score), ('stop', g.stop)]:
            j = enc.timestamp_us.searchsorted(at).clip(1, len(enc)-1)
            g[name+'_encoder_bracket_us'] = np.diff(enc.timestamp_us)[j-1]
        g['mode'] = 3
        g['input'] = 'E5_pub_ZOH'
        g['model_failure'] = 'not_evaluated'
        frames.append(g)
    return pd.concat(frames).sort_index()


def totals(g):
    return dict(n=len(g), flights=g.key.nunique(), days=g.date.nunique())


def label_counts(g):
    labels = g.labels.str.split('|').explode()
    return {k: int((labels == k).sum()) for k in [
        *[name+sign for name in CHANNELS for sign in '+-'], 'small', 'mixed', 'left_only', 'right_only',
        *[name+'_reverse' for name in CHANNELS], *[name+a+b for name in ['mc', 'dr'] for a in '+-' for b in '+-']]}


def funnel(rows, pairs):
    for family, g in rows.groupby('family'):
        yield dict(family=family, stage='all', n=g.groupby('key').candidates.first().sum(),
                   flights=g.key.nunique(), days=g.date.nunique())
        for stage, mask in [('disjoint', g.command.notna()), ('command', g.command), ('quality', g.status == 'ok'),
                            ('context', (g.status == 'ok') & g.context)]:
            sub = g[mask]
            yield dict(family=family, stage=stage, **totals(sub), **label_counts(sub),
                       motor_change=sub.motor_change.sum(), withdraw=sub.withdraw.eq(True).sum(),
                       hall=sub.hall.sum(), strict=sub.strict.sum(), near=sub.near.sum())
        if family == '500':
            for stage in ('base', 'strict', 'context_same', 'primary_extra', 'strict_extra'):
                p = pairs if stage == 'base' else pairs[pairs[stage]]
                sub = g[g.match_key.isin(set(p.a) | set(p.b))]
                yield dict(family=family, stage=stage+'_pairs', pairs=len(p), **totals(sub), **label_counts(sub))


def direction(rows, delta):
    """Empirical screen, sign agreement with the recorded command coordinate only."""
    for family, g in rows[rows.status == 'ok'].groupby('family'):
        background = g[g.labels == 'small']
        for signal in delta.columns:
            values = delta.loc[background.match_key, signal].dropna()
            threshold = values.abs().quantile(.9)
            yield dict(family=family, signal=signal, channel='small', n=len(values),
                       median=values.median(), std=values.std(), abs90=threshold)
            for channel in CHANNELS:
                sub = g[g.labels.str.contains(channel+'[+-]')]
                if sub.empty:
                    continue
                signed = delta.loc[sub.match_key, signal].to_numpy()*np.sign(sub[channel+'_mean'].to_numpy())
                signed = signed[np.isfinite(signed)]
                clear = signed[abs(signed) > threshold]
                yield dict(family=family, signal=signal, channel=channel, n=len(signed),
                           same=(signed > 0).sum(), resolved=len(clear), same_resolved=(clear > 0).sum(),
                           same_fraction=(signed > 0).mean() if len(signed) else np.nan,
                           resolved_fraction=(clear > 0).mean() if len(clear) else np.nan, abs90=threshold)


def summary(root, private, public):
    src = root/'index'
    private.mkdir()
    public.mkdir()
    audit = pd.read_parquet(src/'audit.parquet')
    rows = enrich(root, pd.read_parquet(src/'supports.parquet'))
    pairs = pd.read_parquet(src/'pairs.parquet')
    legacy = pd.read_parquet(src/'legacy.parquet')
    delta = pd.read_parquet(src/'delta.parquet').set_index('match_key')
    main = rows[rows.family == '500']
    good = main[main.status == 'ok']
    for name, frame in [('events', main), ('drift', rows[rows.family.isin(['2000', '3000', '4000', '5000'])]),
                        ('beats', rows[rows.family.str.startswith('b')]),
                        ('other', rows[rows.family.isin(['100', '200', '1000'])])]:
        frame.to_parquet(private/(name+'.parquet'), index=False)
    save(pd.DataFrame(bridge(root, audit)), public/'bridge.csv')
    save(pd.DataFrame(funnel(rows, pairs)), public/'funnel.csv')
    save(pd.DataFrame(direction(rows, delta)), public/'resolution.csv')
    days = []
    for date, g in audit.groupby('flight_date'):
        rec = dict(date=date, part=g.part.iloc[0], flights=len(g), hall=g.hall.gt(0).sum(),
                   controllers=g.controller.nunique(), known=g.firmware.notna().sum(), tas1=(g.source == 1).sum(),
                   switches=g.switches.sum(), motor_min=g.motor_lo.min(), motor_max=g.motor_hi.max())
        if rec['part'] == 'dev':
            for key, pool in [('legacy', legacy), ('legacy_hall', legacy[legacy.hall]), ('native', good)]:
                group = pool[pool.date == date]
                rec.update({key+'_'+k: v for k, v in dict(**totals(group),
                           diff=group.labels.str.contains('diff[+-]').sum(), small=(group.labels == 'small').sum()).items()})
        days.append(rec)
    save(pd.DataFrame(days), public/'days.csv')
    site = []
    for v, _ in POINTS:
        for stage, group in [('speed', good[good[f'dv{v}'].abs() <= .25]),
                             ('both', good[(good[f'dv{v}'].abs() <= .25) & (good[f'df{v}'].abs() <= .1)])]:
            site.append(dict(speed=v, stage=stage, **totals(group), **label_counts(group)))
    save(pd.DataFrame(site), public/'sites.csv')
    stats = rows.groupby(['family', 'status']).size().unstack(fill_value=0).reset_index()
    save(stats, public/'quality.csv')
    clocks = []
    for part, g in audit.groupby('part'):
        for col in g.filter(regex='_(gap|dt|delay|delay95|age95|pwm_mae)$'):
            if g[col].notna().any():
                clocks.append(dict(part=part, metric=col, n=g[col].count(), median=g[col].median(), maximum=g[col].max()))
    save(pd.DataFrame(clocks), public/'clocks.csv')
    records = []
    for path in sorted([*src.glob('*.parquet'), *private.glob('*.parquet')]):
        records.append(dict(path=path.relative_to(root), rows=pq.ParquetFile(path).metadata.num_rows, sha256=digest(path)))
    save(pd.DataFrame(records), public/'files.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ['root', 'private', 'public']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summary(args.root, args.private, args.public)
