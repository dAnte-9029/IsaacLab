"""T05 single-batch data boundary. Metadata only until the exclusive batch marker."""
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import t01_native as n
import t02_data as data
import t05_level as level

BASE = Path.home()/'flap-system-identification/dataset'/n.KEY
LOCAL = Path('logs/t05_r01')
OUT = Path('docs/audits/2026-12-26-t05')
DEV = Path('logs/t02_r01')
REVIEW = {'2026-09-27':3, '2026-09-29':9}
FIELDS = list(dict.fromkeys(n.META+n.STATE+level.cols))
OPEN = LOCAL/'opened.json'


def identities():
    m,dev = data.lock()
    manifest = json.loads((BASE/'dataset_manifest.json').read_text())
    for name in ['flight_provenance.json','split_manifest.json']:
        assert n.digest(BASE/name)==manifest['artifact_sha256'][name]
    rows = json.loads((BASE/'split_manifest.json').read_text())['assignments']
    allow = n.c.partition(rows)
    prov = {r['flight_id']:r for r in json.loads((BASE/'flight_provenance.json').read_text()) if r['flight_id'] in allow}
    roster = {}
    audit = pd.read_parquet(data.ROOT/'index/audit.parquet',columns=['key','source','switches']).set_index('key')
    for k,a in enumerate(x for x in rows if x['flight_id'] in allow):
        r = prov[a['flight_id']]
        info = json.loads((data.ROOT/str(k)/'info.json').read_text())
        assert all(r[f]==v for f,v in a.items()) and r['sampling_group']=='main_50hz'
        assert all(info[f]==r[f] for f in ['flight_date','flight_index','start_us','end_us','firmware',
                                            'firmware_verified','transmission_ratio','exclude_intervals_us'])
        assert info['version']==n.c.MANIFEST and info['key']==k and info['part']==allow[a['flight_id']]
        assert info['hardware']==(n.token(r['sys_uuid']) if r['sys_uuid'] else '')
        assert (k in dev)==(info['part']=='dev')
        if k not in dev:
            assert info['firmware_verified'] and info['hardware'] and info['flight_date'] in REVIEW
            assert audit.loc[k,'switches']==0 and audit.loc[k,'source']==(-1 if k==86 else 1)
        roster[k] = dict(r,**info)
    assert len(roster)==len({r['sha256'] for r in roster.values()})==94
    assert pd.Series([r['flight_date'] for r in roster.values() if r['part']=='review']).value_counts().to_dict()==REVIEW
    return roster,m,manifest


def authorize(r,review):
    date = r['flight_date']
    if (r['split']!='train' or n.c.DAYS.get(date)!=r['part'] or
        (review and (date not in REVIEW or r['part']!='review' or not OPEN.exists())) or
        (not review and r['part']!='dev')):
        raise ValueError('T05 partition')


def air_vertical(path, r):
    # Instance zero, T01 fixed-layout ULog decoder, only these two topics.
    names = {'airspeed_validated':'tas','vehicle_local_position':'vert'}
    data = {v: [] for v in names.values()}
    formats, ids = {}, {}
    buf = path.read_bytes()
    if buf[:7] != b'ULog\x01\x12\x35':
        raise ValueError('ULog magic')
    i = 16
    while i + 3 <= len(buf):
        n, k = struct.unpack_from('<HB', buf, i)
        j = i + 3
        i = j + n
        if i > len(buf):
            break
        if k == 68:
            msg = ids.get(struct.unpack_from('<H', buf, j)[0])
            if msg and r['start_us'] <= struct.unpack_from('<Q', buf, j+2)[0] <= r['end_us']:
                data[msg].append(buf[j+2:i])
        elif k == 70:
            name, fields = buf[j:i].decode().split(':', 1)
            if name in names:
                formats[names[name]] = fields
        elif k == 65:
            name = buf[j+3:i].decode()
            if not buf[j] and name in names:
                ids[struct.unpack_from('<H', buf, j+1)[0]] = names[name]
    selected = dict(tas=['true_airspeed_m_s','airspeed_source'],vert=['z_deriv'])
    types = dict(uint64_t='u8', uint32_t='u4', int32_t='i4', uint16_t='u2', int16_t='i2',
                 uint8_t='u1', int8_t='i1', float='f4', double='f8', bool='?')
    frames = {}
    for key, rows in data.items():
        if not rows:
            continue
        desc = []
        for field in formats[key].strip(';').split(';'):
            typ, col = field.split()
            if col.startswith('_padding'):
                continue
            base, _, size = typ.rstrip(']').partition('[')
            desc.append((col, '<' + types[base], (int(size),) if size else ()))
        arr = np.frombuffer(b''.join(rows), dtype=desc)
        if len(arr) != len(rows):
            raise ValueError(key)
        frames[key] = pd.DataFrame(dict(timestamp_us=arr['timestamp'].astype('i8'),
                                        **{col:arr[col] for col in selected[key]}))
    return frames


def project(r,manifest,review):
    authorize(r,review)
    root = Path(manifest['config']['source_root']).resolve()
    path = (root/r['log_path']).resolve()
    assert path.is_relative_to(root) and n.digest(path)==r['sha256']
    d = air_vertical(path,r)
    assert d['tas'].airspeed_source.eq(-1 if r['key']==86 else 1).all()
    if r['key']==86:
        d['tas']['true_airspeed_m_s'] = np.nan
    d.update(data.read(r['key'],'m s ref'))
    for key in 'e f h p q w'.split():
        d[key] = n.read(BASE/f'native_{n.TOPICS[key]}_train.parquet',r,'timestamp_us',None)
    filters = [('flight_id','=',r['flight_id']),('state_publication_us','>=',r['start_us']),
               ('state_publication_us','<=',r['end_us'])]
    d['state'] = pq.read_table(BASE/'samples_train.parquet',columns=FIELDS,filters=filters,use_threads=False).to_pandas()
    assert d['state'].sampling_group.eq('main_50hz').all()
    return d


def supports(d,r):
    s = data.s
    a,o,_,_ = s.candidates(d['state'])
    native = s.tape(d['m'],d['s'])
    x = pd.DataFrame(s.supports(d,r,native,a,o))
    if x.empty:
        return x
    events = [s.event(native,z.t,z.stop) if z.command else dict(labels='invalid') for z in x.itertuples()]
    return pd.concat([x,pd.DataFrame(events)],axis=1).assign(
        key=r['key'],date=r['flight_date'],part=r['part'],ratio=r['transmission_ratio'])


def windows(x):
    good = x[x.status.eq('ok') & x.family.isin(['100','200','500','1000','b1','b2','b3'])]
    motor = good[good.family.eq('1000') & (good.labels.str.contains('motor[+-]')|good.labels.eq('small'))]
    return pd.concat([good]+[motor.assign(family='1000at'+str(h),stop=motor.t+h*1000) for h in [200,500]],
                     ignore_index=True)


def histories(r,d,x):
    s = data.s
    a,o,_,hist = s.candidates(d['state'])
    g = x[x.family.eq('500') & x.status.eq('ok')].copy()
    ctx = s.context(d,g.t.values)
    g['context'] = np.isfinite(ctx).all((1,2))
    g['phase'] = 'hall' if len(d['h']) else 'relative'
    for k in ['hardware','controller','firmware']:
        g[k] = r[k]
    assert (o[g.slot.values]==g.origin).all()
    return g,np.concatenate([hist[g.slot.values],ctx],axis=2),s.tape(d['m'],d['s'])


def pairs(items):
    p = data.pairs
    g = pd.concat([a for a,b,c in items],ignore_index=True)
    x = np.concatenate([b for a,b,c in items])
    tapes = {a.key.iloc[0]:c for a,b,c in items if len(a)}
    for date,sub in g[g.context & g.hardware.ne('')].groupby('date'):
        ids = sub.index.to_numpy()
        v = x[ids,-1]
        features = np.c_[v[:,:3]/.75,v[:,7:10]/.75,v[:,10]/.5,v[:,11:15]/.05]
        ix = data.cKDTree(features).query_pairs(1.000001,p=np.inf,output_type='ndarray')
        counts = dict(date=date,primary=0,strict=0,primaryDiff=0,strictDiff=0)
        for i,j in ids[ix]:
            l,r = g.iloc[i],g.iloc[j]
            if l.key==r.key or abs(l.ratio-r.ratio)>.001 or any(l[k]!=r[k] for k in ['hardware','controller','firmware','phase']):
                continue
            err = p.distance(x[[i]],x[[j]])[0]
            if (err>p.PRIMARY).any():
                continue
            dx = x[i]-x[j]
            trend = dx[-1]-dx[0]
            ref = np.linalg.norm(dx[:,16:],axis=1)
            extra = max(abs(dx[-1,15]),p.rms(dx[:,15]),ref[-1],p.rms(ref),
                        np.linalg.norm(trend[:3]),np.linalg.norm(trend[7:10]))
            amp,_,dom = p.difference(tapes[l.key],tapes[r.key],l.t,r.t)
            hist = p.coords(dx[:,11:15])
            for name,lim,cut in [('primary',p.PRIMARY,.75),('strict',p.STRICT,.5)]:
                if extra<=cut and (err<=lim).all():
                    counts[name]+=1
                    counts[name+'Diff']+=int(dom[2] and amp[2]>=2*max(p.rms(hist)[2],abs(hist[-1,2])))
        yield counts
