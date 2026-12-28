"""Exact comparisons, including NaN positions. No trajectories written."""
import json
from online import ROOT, D, np, r
from interface import original
from c1a_native import MEM


def compare(a,b):
    first = []
    peaks = {}
    for k,x in a.items():
        y = b[k][:len(x)]
        assert x.shape==y.shape,k
        neq = (x!=y)&~(np.isnan(x)&np.isnan(y))
        if neq.any():
            j = np.argwhere(neq)[0]
            first.append((int(j[0])*(8 if k in CONTROL else 1),k,j.tolist()))
            diff = abs(x[neq].astype(float)-y[neq])
            peaks[k] = float(diff.max()) if np.isfinite(diff).all() else 'nonfinite'
    return dict(fields=len(a),first=min(first) if first else None,nonzero=peaks)


CONTROL = 'obs window raw calc source received'.split()
INPUT = 'request target clipped flags limited'.split()


def slot(data,i,start=0):
    return {k:x[start*(1 if k in CONTROL else 8):,i] for k,x in data.items()}


def memory(batch):
    return {k:getattr(batch.sim.e,k)[0].numpy().copy() for k in MEM}


def verify(batch,result,repair):
    name = f'{batch.v}-{batch.m}-SPCnative'
    archive = r.c.read(ROOT/name)
    reference = json.loads((D/'force.json').read_text())[name]
    e = batch.sim.e
    wrench = e._tail_model.compute_wrench
    forces = result['force'] = []
    pending = []
    local_force = [False]

    def capture(**kw):
        if pending:
            pending.pop()
            ids = e._joint_ids[2:]
            row = dict(version=e._tail_model.version,source=e.cfg.tail_aero_deflection_source)
            for k,j in zip(['rudder_rad','left_elevon_rad','right_elevon_rad'],ids):
                row[k] = [int(j),e._robot.joint_names[j],e._robot.data.joint_pos[:,j].tolist(),
                          kw[k].reshape(-1).tolist()]
            if local_force[0]:
                for k in ('rudder_rad','left_elevon_rad','right_elevon_rad'):
                    j = int(reference[k][0])
                    col = list(map(int,ids)).index(j)+2
                    expected = [reference[k][2][0],float(archive['joint'][576,1,col])]
                    reference[k][2:] = [expected,expected]
            forces.append(row==reference)
            if row!=reference:
                result['force_difference'] = row
        return wrench(**kw)

    e._tail_model.compute_wrench = capture
    initial = memory(batch)

    def collect(count,change=False,local=False):
        pending.append(True)
        local_force[0] = local
        states,inputs,controls = [batch.sim.state()],[],[]
        for n in range(count):
            views = batch.observe()
            assert batch.observe()==views
            raw,u = map(np.stack,zip(*(original(o,t) for o,t in zip(views,batch.trim))))
            if change and n==60:
                u[0] = archive['calc'][300,0]
            _,done = batch.step(u)
            assert not any(done)
            src,received,loads,samples = batch.trace
            controls.append(dict(obs=[o.values for o in views],window=[[o.left,o.n/60,o.valid] for o in views],
                                 raw=raw,calc=u,source=src,received=received))
            states.extend(samples)
            inputs.extend({k:l[k] for k in INPUT} for l in loads)
        return {k:np.stack([s[k] for s in rows]) for rows in (states,inputs,controls) for k in rows[0]}

    def comparisons(data,ref):
        return [compare(slot(data,i),slot(ref,i)) for i in range(batch.size)]

    first = archive
    if not repair:
        first = collect(360)
        result["archive"] = comparisons(first,archive)
        batch.reset()
        second = collect(360)
        result["repeat"] = comparisons(second,first)
        result["repeat_archive"] = comparisons(second,archive)
    if batch.size==2:
        if not repair:
            batch.reset()
        alt = collect(72,change=True)
        result['neighbor_action'] = compare(slot(alt,1),slot(first,1))
        result['same_before'] = compare({k:x[:60 if k in CONTROL else 480+int(k not in INPUT)]
                                         for k,x in slot(alt,0).items()},slot(first,0))
        result['action'] = compare(slot(alt,0),slot(first,0))
        for k in ('received','target','joint'):
            x,y = alt[k][:,0],first[k][:len(alt[k]),0]
            j = int(np.flatnonzero((x!=y).any(1))[0])
            result[k] = [j,x[j].tolist(),y[j].tolist()]
        view = batch.observe()[1]
        queue = np.stack(batch.queues[1])
        batch.reset(0)
        assert batch.observe()[1]==view and batch.last_valid[1]==view
        np.testing.assert_array_equal(queue,batch.queues[1])
        assert not batch.queues[0] and batch.last_valid[0] is None and batch.sensors[0].cursor==1
        result['reset_memory'] = [k for k,x in memory(batch).items() if not np.array_equal(x,initial[k])]
        after = collect(30,local=True)
        result['neighbor_reset'] = compare(slot(after,1),slot(first,1,72))
        result['local_reset'] = compare(slot(after,0),slot(first,0))
        for i,n in enumerate([30,102]):
            sensor = batch.sensors[i]
            assert sensor.cursor==8*n+1 and batch.observe()[i].n==n
            result[f'history{i}'] = compare({k:x[:sensor.cursor] for k,x in sensor.x.items()},slot(first,i))
            result[f'queue{i}'] = compare(dict(calc=np.stack(batch.queues[i])),slot(first,i))
