"""T01 R03 offline ingestion. Run from repository root, with a fresh private output directory."""
import argparse
import hashlib
import json
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import t01_contract as c

BASE = 'ecceb867b5c39f8e9cf0d86af6f80cdc900824f6'
KEY = 'velocity_rate_multistep_v1'
V = ['velocity_ned_m_s_' + x for x in 'xyz']
Q = ['attitude_q_' + x for x in 'wxyz']
W = ['angular_velocity_body_rad_s_' + x for x in 'xyz']
U = ['control_' + x + '_normalized' for x in ('flap_motor', 'left_elevon', 'right_elevon', 'rudder')]
STATE = V + Q + W + ['flap_frequency_hz'] + U
META = ('sample_in_flight state_measurement_us state_publication_us segment_id valid_frequency '
        'valid_encoder valid_status failsafe nav_state support_start_us support_end_us review '
        'encoder_total_count encoder_age_us frequency_age_us rate_age_us attitude_age_us '
        'motor_age_us servo_age_us status_publication_us position_ned_m_z').split()
WINDOW = 'history_us horizon_us start_sample origin_sample end_sample decision_us support_end_us'.split()
TOPICS = dict(m='actuator_motors', s='actuator_servos', h='hall_event', e='encoder_count',
              f='flap_frequency', w='vehicle_angular_velocity', q='vehicle_attitude',
              p='vehicle_local_position', status='vehicle_status', phase='wing_phase')
PREFIX = ('FW_', 'FLAP_', 'SLOW_', 'CA_', 'PWM_MAIN_', 'ASPD_', 'NPFG_', 'TECS_')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def identities(root):
    for name in ('velocity_rate_dataset_registry', KEY):
        file = f'configs/data/{name}.yaml'
        expected = subprocess.check_output(['git', '-C', root, 'show', BASE + ':' + file])
        if (root / '.worktrees/periodic-architecture-v22' / file).read_bytes() != expected:
            raise ValueError('E5 configuration mismatch')
    d = root / 'dataset' / KEY
    if digest(d / 'dataset_manifest.json') != c.MANIFEST:
        raise ValueError('manifest')
    manifest = json.loads((d / 'dataset_manifest.json').read_text())
    artifacts = manifest['artifact_sha256']
    names = [n for n in artifacts if n.endswith('_train.parquet')]
    if len(names) != 12:
        raise ValueError('artifact count')
    for name in names + ['split_manifest.json', 'flights.csv', 'flight_provenance.json', 'build_config.yaml']:
        if digest(d / name) != artifacts[name]:
            raise ValueError(name)
    allowed = c.registered_train(root)
    assignments = json.loads((d / 'split_manifest.json').read_text())['assignments']
    table = pd.read_csv(d / 'flights.csv').set_index('flight_id', drop=False)
    prov = {x['flight_id']: x for x in json.loads((d / 'flight_provenance.json').read_text())}
    rows = []
    for a in assignments:
        fid = a['flight_id']
        if fid not in allowed:
            continue
        r = prov[fid]
        if (any(r[k] != v for k, v in a.items()) or r['sampling_group'] != 'main_50hz'
                or any(r[k] != table.loc[fid, k] for k in [*a, 'start_us', 'end_us', 'sampling_group'])
                or int(fid.split(':')[1]) != r['flight_index'] or r['start_us'] >= r['end_us']):
            raise ValueError('identity')
        rows.append(dict(r, part=allowed[fid], key=len(rows)))
    if len({r['sha256'] for r in rows}) != 94 or sum(r['part'] == 'dev' for r in rows) != 82:
        raise ValueError('split')
    return rows, manifest['config']


def extra(path, r):
    """Decode just the selected fixed-size ULog fields, instance zero. No geographical fields."""
    names = {'airspeed_validated': 'tas', 'vehicle_rates_setpoint': 'ref', 'actuator_outputs': 'out'}
    if r['part'] == 'dev':
        names['vehicle_local_position'] = 'vert'
    data = {v: [] for v in names.values()}
    formats, ids, params = {}, {}, {}
    changes = 0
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
        elif k == 80:
            end = j + 1 + buf[j]
            typ, name = buf[j+1:end].decode().split()
            if name.startswith(PREFIX + ('EKF2_IMU_POS', 'SENS_BOARD', 'IMU_GYRO_', 'IMU_DGYRO_')):
                if ids:
                    changes += 1
                else:
                    params[name] = struct.unpack_from('<f' if typ == 'float' else '<i', buf, end)[0]
    selected = dict(tas=['true_airspeed_m_s', 'airspeed_source'], ref=['roll', 'pitch', 'yaw'],
                    out=['noutputs', 'output'], vert=['z_deriv'])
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
        cols = {'timestamp_us': arr['timestamp'].astype('i8')}
        for col in selected[key]:
            if col == 'output':
                cols.update({f'pwm{x+1}': arr[col][:, x] for x in (0, 1, 2, 4)})
            elif key != 'tas' or col != 'true_airspeed_m_s' or r['part'] == 'dev':
                cols[col] = arr[col]
        frames[key] = pd.DataFrame(cols)
    return params, changes, frames


def extract(root, out, config, r):
    path = Path(config['source_root']) / r['log_path']
    params, changes, frames = extra(path, r)
    if any(params.get(k) != v for k, v in config['required_mapping_parameters'].items()):
        raise ValueError('allocation')
    if params.get('FLAP_RATIO') != r['transmission_ratio']:
        raise ValueError('ratio')
    d = root / 'dataset' / KEY
    dev = r['part'] == 'dev'
    for key, topic in TOPICS.items():
        file = d / f'native_{topic}_train.parquet'
        cols = None
        if not dev and key not in ('m', 's', 'status'):
            cols = ['timestamp_us', 'timestamp_sample_us']
            if key == 'e':
                cols.append('device_id')
        frames[key] = read(file, r, 'timestamp_us', cols)
    if dev:
        frames['state'] = read(d / 'samples_train.parquet', r, 'state_publication_us', META + STATE)
        frames['legacy'] = read(d / 'windows_train.parquet', r, 'decision_us', WINDOW,
                                [('history_us', '=', 500000), ('horizon_us', '=', 500000)])
    cfg = {k: v for k, v in params.items() if k.startswith(PREFIX)}
    info = {k: r[k] for k in ('key', 'part', 'flight_date', 'flight_index', 'start_us', 'end_us',
                              'firmware', 'firmware_verified', 'transmission_ratio', 'exclude_intervals_us')}
    info.update(params=params, changes=changes, controller=token(cfg), hardware=token(r['sys_uuid'])
                if r['sys_uuid'] else '', wing='unknown', version=c.MANIFEST)
    sub = out / str(r['key'])
    sub.mkdir()
    for name, frame in frames.items():
        frame.to_parquet(sub / (name + '.parquet'), index=False)
    (sub / 'info.json').write_text(json.dumps(info))
    return dict(key=r['key'], **{k: len(v) for k, v in frames.items()})


def token(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def read(file, r, clock, cols, conditions=()):
    if (r['split'] != 'train' or r['sampling_group'] != 'main_50hz'
            or c.DAYS.get(r['flight_date']) != r['part'] or not file.name.endswith('_train.parquet')
            or any(k.startswith('target') for k in cols or [])
            or (not file.name.startswith('native_') and (r['part'] != 'dev' or not cols))):
        raise ValueError('partition or projection')
    filters = [('flight_id', '=', r['flight_id']), (clock, '>=', r['start_us']),
               (clock, '<=', r['end_us']), *conditions]
    return pq.read_table(file, columns=cols, filters=filters, use_threads=False).to_pandas().drop(
        columns='flight_id', errors='ignore')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    rows, config = identities(args.root)
    args.out.mkdir()
    with ThreadPoolExecutor(4) as pool:
        counts = list(pool.map(lambda r: extract(args.root, args.out, config, r), rows))
    pd.DataFrame(counts).to_csv(args.out / 'counts.csv', index=False)
