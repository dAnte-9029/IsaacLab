"""Read-only C7 register and causal history. No scoring observations."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
C7 = HERE.parent / '2026-12-29-fwc-s07-t01-r01'
sys.path.insert(0, str(C7))
import archive as ar
from archive import np, pd, grid, interp, slot, scenario
from readout import template, deg, trap

EQ = np.testing.assert_array_equal
EPS = 16*np.finfo('f4').eps
LIMIT = float(np.float32(.7105))
MAP = pd.read_csv(ar.A/'maps.csv').set_index('day')


def legal(r):
    ticks = r.t + np.arange(-30, 30)*1e6/60
    data = {}
    commands = []
    for k in 'pqwehfms':
        path = Path('logs/t01_r03')/str(r.key)/(k+'.parquet')
        ts, sample = 'timestamp_us', 'timestamp_sample_us'
        pub = 'availability_us' if k in 'ef' else ts
        cols = list(dict.fromkeys([ts, pub]+([sample] if k in 'pqwef' else [])))
        clocks = pd.read_parquet(path, columns=cols)
        src = sample if sample in clocks and clocks[sample].min()>0 else ts
        t, p = clocks[src].values, clocks[pub].values
        assert (np.diff(t)>0).all() and (np.diff(p)>=0).all()
        first = t.searchsorted(ticks[0], 'right')-1 if k in 'msf' else t.searchsorted(r.start)
        end = p.searchsorted(ticks[-1] if k in 'ms' else r.t, 'right')
        assert 0<=first<end and (k in 'ms' or t[end-1]<=r.t)
        lo, hi = min(r.start, t[first]), max(r.support, t[end-1])
        if k in 'pqw':
            assert t[first]<=r.t
            hi = max(hi, t[t.searchsorted(r.stop)])
        if r.day=='2026-09-13' and r.flight==4:
            assert hi<98734722 or lo>104517960
        if k in 'ms':
            fields = [f'control[{i}]' for i in range(1 if k=='m' else 3)]
        else:
            fields = dict(p='vx vy vz', q='q[1] q[2] q[3] q[0]', w='xyz[0] xyz[1] xyz[2]',
                          e='total_count', h='pulse_count', f='frequency_hz')[k].split()
        z = pd.read_parquet(path, columns=[src]+fields,
                            filters=[(src,'>=',int(t[first])),(src,'<=',int(t[end-1]))])
        EQ(z[src], t[first:end])
        values = z[fields].values.astype(float)
        if k in 'ms':
            ix = p[first:end].searchsorted(ticks,'right')-1
            assert ix.min()>=0 and max(ticks-p[first:end][ix])<=160000
            commands.append(values[ix])
        else:
            data[k] = ar.prior((t[first:end],p[first:end],values),r.t)
    age = (r.t-data['q'][0][-1])/1000
    assert 0<=age<=30
    h, pulses = data['h']
    et, enc = data['e']
    c = enc[:,0]/(4096*r.ratio)
    f = data['f'][1][-1,0]
    phi = (c[-1]-interp(et,c,h[h<=et[-1]][-1])+f*(r.t-et[-1])*1e-6)%1
    assert abs(phi-r.phi)<1e-7
    H = ar.cycle(h[-2:],pulses[-2:,0],et,c)
    wt, w = data['w']
    past = None
    if H and wt[0]<=h[-2] and wt[-1]>=h[-1]:
        past = H[1], interp(wt,w[:,1],H[0])
        assert (np.diff(H[1])>0).all()
    return dict(age=age, past=past, q0=w[-1,1], f=f, cmd=np.column_stack(commands),
                p=data['p'][1][-1], q=data['q'][1][-1])


def prepare():
    s = ar.register().query("role=='unused'").copy()
    assert ar.counts(s)==(65,23,6)
    s = ar.metadata(s)
    loc = ar.slots(s)
    hist = {r.Index:legal(r) for r in s.itertuples()}
    s['history'] = [hist[i]['past'] is not None for i in s.index]
    assert s[s.history].group.value_counts().to_dict()=={'mixed':33,'small':12,'diff+':8,'diff-':9}
    print('history',ar.counts(s[s.history]), 'age range',np.ptp([x['age'] for x in hist.values()]))
    return s,loc,hist


def codec(tape):
    f,c,d,y = tape.astype('f4').T
    a = (2*f/5-1).clip(-1,1)
    b = (np.column_stack([y,c+d,c-d])/np.float32(LIMIT)).clip(-1,1)
    return np.c_[a,b], np.c_[.5*(a+1)*5,b*np.float32(LIMIT)]


def first(x):
    idx = np.flatnonzero(np.asarray(x).reshape(len(x),-1).any(axis=1))
    return int(idx[0]) if len(idx) else -1


STATES = ('t position velocity link_velocity omega quat euler wind phase frequency joint '
          'joint_velocity history episode governed throttle accel').split()


def check_pair(a,b):
    j = first(a['decoded']!=b['decoded'])
    assert j<0 or j%8==0
    stop = 241 if j<0 else j+1
    for k in STATES:
        EQ(a[k][:stop],b[k][:stop],err_msg=k)
    dif = dict(request=j//8)
    for name in ['target','actual','q','p','r','vel','ang']:
        dif[name] = first(a[name]!=b[name])
    assert dif['target']<0 or dif['target']>=j>=0
    return dif


def read_group(loc, r, h, rud, wind):
    p,j = loc[r.Index,wind,rud]
    def file(v):
        return p.with_name(p.name.replace('meta.npz',v+'.npz'))
    tape,raw,w,phi = [slot(p,k,j,0) for k in ['tape','raw','w','phi']]
    assert tape.shape==(60,4) and abs(phi-r.phi)<1e-8
    m = MAP.loc[r.day]
    u = h['cmd']
    slopes = [m.kL,m.kR,rud] if rud else [0]*3
    approx = [6.216447,1.883937,.373173]+(u[:,1:]-m[['L','R','rud']].values)*slopes
    np.testing.assert_allclose(raw,approx,rtol=0,atol=2e-6)
    l,right,y = np.radians(raw).clip(-LIMIT,LIMIT).T
    EQ(tape,np.c_[(m.a+m.b*u[:,0]).clip(0,5),(l+right)/2,(l-right)/2,y])
    def start(k):
        return slot(file('start'),k,j,0)
    EQ(start('u'),tape[29].astype('f4'))
    mem = np.concatenate([start(k) for k in ['_actions','_act_cmd','_act_lpf']])
    EQ(mem[:4],codec(tape[29:30])[0][0])
    root = start('root')
    joints, rates = start('joint'), start('jv')
    assert not slot(p,'preflags',j,1)[:,[0,1,4,5,6]].any()
    initial = {k:start(v) for k,v in zip(['phase','frequency','governed','throttle'],
                                          ['_phase','_freq','_applied_frequency_hz','_phase_throttle'])}
    branches = {}
    for v in ('0M4' if rud else 'M' if wind=='Wt' else '4'):
        a = {k:slot(file(v),k,j,1) for k in STATES+['actual','target','decoded','flags']}
        assert all(np.isfinite(x).all() for x in a.values())
        for k,x in initial.items():
            EQ(a[k][0],x)
        EQ(a['history'][0],mem)
        EQ(np.sort(a['joint'][0]),np.sort(joints))
        EQ(np.sort(a['joint_velocity'][0]),np.sort(rates))
        EQ(a['velocity'][0],root[7:10])
        np.testing.assert_allclose(a['quat'][0],root[3:7],rtol=0,atol=3e-7)
        np.testing.assert_allclose(a['t']-a['t'][0],grid,rtol=0,atol=1e-12)
        tick = tape[30:].copy()
        if v=='0':
            tick[:] = tick[0].copy()
        if v=='M':
            tick[:,1:] = tick[0,1:].copy()
        act, dec = codec(tick)
        EQ(a['decoded'],dec.repeat(8,axis=0))
        EQ(a['history'][1:,:4],act.repeat(8,axis=0))
        a['target'] = a['target'][:,2:]
        EQ(a['actual'],a['joint'][:-1,2:])
        EQ(a['target'],a['decoded'][:,1:])
        a['ang'] = np.unwrap(a['euler']*ar.sign,axis=0)
        a['vel'] = a['link_velocity']*ar.sign+w
        a['p'],a['q'],a['r'] = (a['omega']*ar.sign).T
        a['turn'] = np.unwrap(a['phase'])/(2*np.pi)
        assert np.all(np.diff(a['turn'])>0) and abs((a['turn'][0]-phi+.5)%1-.5)<1e-5
        assert abs(a['q'][0]-h['q0'])<2e-6 and abs(a['frequency'][0]-h['f'])<1e-6
        np.testing.assert_allclose(a['vel'][0],h['p'],atol=4e-6,rtol=0)
        branches[v] = a
    return branches,tape,w


def phase(a,b):
    EQ(a['decoded'][:,0],b['decoded'][:,0])
    for k in ['governed','throttle','frequency','phase','turn']:
        EQ(a[k],b[k])


def inputs(a,old):
    f,y,l,r = a['decoded'][::8].T
    x = np.c_[f,l,r,(l+r)/2,(l-r)/2,y]
    change = x-x[0]
    channels = ['motor','left','right','common','diff','rudder']
    result = {}
    for k,z,scale in zip(channels,change.T,[5]+[LIMIT]*5):
        peak = z[abs(z).argmax()]
        valid = abs(z)>EPS*scale
        signs = np.sign(z[valid])
        result[k] = dict(first=first(valid),digital=first(z!=0),peak=peak,
                         pos=z.clip(0).sum()/60,neg=z.clip(max=0).sum()/60,
                         reversals=(np.diff(signs)!=0).sum(),active=bool(valid.any()),
                         sat=bool(((abs(x[:,channels.index(k)])>=scale)|((f==0)&(k=='motor'))).any()))
    c = change[:,3]
    before = old[:,1]-old[0,1]
    area = c.sum()/60
    result['common'].update(area=area)
    return result,dict(peak=int(np.sign(c[abs(c).argmax()])),old=int(np.sign(before[abs(before).argmax()])),
                       area=area,si=int(np.sign(area)) if abs(area)>EPS*LIMIT*.5 else 0)


def audit(s,loc,hist):
    results = []
    for r in s.itertuples():
        h = hist[r.Index]
        for wind in ['Wt','Wbeta']:
            ns,nt,w = read_group(loc,r,h,0,wind)
            nm = next(iter(ns.values()))
            if wind=='Wt':
                ref = w
            else:
                np.testing.assert_allclose(w,scenario(dict(h,wind=ref),wind)[0],atol=1e-9)
            for rud in [10,-10]:
                b,tape,ws = read_group(loc,r,h,rud,wind)
                EQ(ws,w)
                EQ(tape[:,0],nt[:,0])
                phase(b['M'],b['4'])
                phase(b['M'],nm)
                timing = {k:check_pair(b[k[0]],b[k[1]]) for k in ['0M','M4','04']}
                channels,sign = inputs(b['4'],tape[30:])
                results.append(dict(i=r.Index,day=r.day[-2:],key=r.key,group=r.group,hist=r.history,
                                    case=wind+str(rud),b=b,nm=nm,timing=timing,channels=channels,
                                    **sign,**{k:v['active'] for k,v in channels.items()}))
    return pd.DataFrame(results)
