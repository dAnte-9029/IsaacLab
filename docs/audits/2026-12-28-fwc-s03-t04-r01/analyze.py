"""Run from repo root after launch.sh. B is always read in original G."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import c1c_analyze as c
from c1a_math import average
from scipy.interpolate import make_interp_spline
from compare import OUT, R, switches
from intervene import Law
from mirror import initial

D = Path(__file__).resolve().parent
ROOT = Path('logs/fwc_t04_r01')
tables = defaultdict(list)
OBS = 'phi rate line tas h w'.split()
ACT = 'f s d rud L R'.split()


def read(speed, mode, branch):
    name = f'{speed}_{branch}' + ('r' if mode=='ramp' else '')
    if branch=='B':
        z = c.read(OUT/f'{speed}-{mode}')
    else:
        path = ROOT/name
        start,end,rc = map(int,(ROOT/(name+'.exit')).read_text().split())
        assert (path/'DONE').read_text()=='G actual_joint_position'
        parts = []
        for j in range(4):
            with np.load(path/f'part{j}.npz') as f:
                part = dict(f)
            for k,a in part.items():
                if len(a)==2401 and j:
                    np.testing.assert_array_equal(parts[-1][k][-1],a[0])
                    part[k] = a[1:]
            parts.append(part)
        z = {k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
        tables['jobs'].append(dict(job=name,slots=z['phase'].shape[1],steps=len(z['request']),
                                   ticks=len(z['raw']),seconds=end-start,exit=rc))
    assert not z['wind'].any()
    assert len(z['phase'])==9601 and len(z['request'])==9600
    np.testing.assert_allclose(z['t'],np.arange(9601)[:,None]/480+np.zeros_like(z['t']),atol=1e-9)
    law = Law(speed,c.command(initial(speed,mode)).astype('f'),branch)
    records = []
    for n in range(1200):
        samples = [{k:z[k][j] for k in ('phase','euler','omega','velocity','position')}
                   for j in range(max(0,8*n-7),8*n+1)]
        records.append(law.command(samples,mode,n))
    for k,col in zip(('request','raw','obs','used','pre_gain'),zip(*records)):
        a = np.stack(col)
        if k=='request':
            a = a.astype('f').repeat(8,axis=0)
        if k in z:
            np.testing.assert_array_equal(a,z[k])
        else:
            assert branch=='B'
            z[k] = a
    return z


def lag(ident,t,angles,edges,phase):
    # Common error from one stale encoder. No extrapolation at file start.
    for side,a in zip('LR',angles.T):
        err = (np.interp(t[1:]-.001,t,a)-a[1:])/2
        integral = make_interp_spline(t,a,k=1).antiderivative()
        def cumulative(q):
            return (integral(q-.001)-integral(q))/2
        win = (cumulative(t[97:])-cumulative(t[1:-96]))/.2
        beats = np.diff(cumulative(edges/480))/np.diff(edges/480)
        idx = np.arange(2400,len(t),8)
        phi = np.unwrap(phase.astype(float))
        left = np.interp(phi[idx]-2*np.pi,phi,t)
        idx = idx[left>=5]
        left = left[left>=5]
        trail = (cumulative(t[idx])-cumulative(left))/(t[idx]-left)
        for kind,data,clock in [('sample',err,t[1:]),('200ms',win,t[97:]),('beat',beats,edges[1:]/480),
                                ('trailing',trail,t[idx])]:
            mask = clock>=5+(.2 if kind=='200ms' else 0)
            x = data[mask]
            j = abs(x).argmax()
            tables['lag'].append(dict(**ident,side=side,window=kind,n=len(x),peak=x[j],
                                      at=clock[mask][j],rms=np.mean(x*x)**.5))


def channels(z,i,v,m,n):
    y = c.state(z,i)[:n+1]
    row = {k:y[:,c.NAMES.index(k)] for k in 'roll pitch yaw p q r vz tas z governor'.split()}
    row['cross'] = c.cross(y[:,0],y[:,1],c.reference(v,m,300)[0][i],v)
    row['phase'] = np.unwrap(z['phase'][:n+1,i].astype(float))/(2*np.pi)
    def add(layer,arr):
        row.update({layer+'_'+k:x for k,x in zip(ACT,arr)})
    for key in ('pre_gain','request'):
        a = z[key][:,i].astype(float)
        if key=='pre_gain':
            a = a.repeat(8,0)
        f,s,d,r = a[:n].T
        add(key,[f,*np.degrees([s,d,r,s+d,s-d])])
    for key,a in [('target',z['target'][:n,i]),('actual',y[:,[26,29,30,31]])]:
        f,r,l,h = a.astype(float).T
        if key=='target':
            r,l,h = np.degrees([r,l,h])
        add(key,[f,(l+h)/2,(l-h)/2,r,l,h])
    for k,x in zip(['raw_f','raw_s','raw_d','line','bank','used_s']+['in_'+k for k in OBS],
                   np.c_[z['raw'][:,i],z['used'][:,i],z['obs'][:,i]].T):
        row[k] = x.repeat(8)[:n]
    return row


def summarize(z,b,i,v,m,branch):
    case = c.CASES[m][i]
    ident = dict(speed=v,case=case,branch=branch)
    output = dict(beats=[],actuators=[],switch=[])
    score = c.evaluate(z,v,m,i,output)
    n = round(score['valid']*480)
    a = pd.DataFrame(output['beats'])
    assert n>2400 and len(a)
    edges = c.sections(z['phase'][:n+1,i])
    edges = edges[edges>=2400]
    np.testing.assert_allclose(edges[1:]/480,a.t)
    if branch=='B':
        lag(ident,z['t'][:,i],np.degrees(z['joint'][:,i,3:].astype(float)),edges,z['phase'][:,i])
    gate,tas,line,strict = c.bands(a,v,m=='final')
    formal = gate & tas if m=='final' else gate & tas & line
    for label,mask in [('formal',formal),('strict',strict)]:
        score[label+'_first'] = c.timing(a,mask)[0]
        exits = np.flatnonzero(np.diff(mask.astype(int))<0)+1
        score[label+'_exits'] = len(exits)
        score[label+'_exit_beats'] = ' '.join(map(str,exits+1))
    act = output['actuators'][0]
    margin = min(act[k+'_margin'] for k in ('rud','left','right'))
    score.update(branch=branch,beats=len(a),period=np.mean(a.t-a.start),margin=margin,
                 clip=act['clip'],limited=act['limited'],mix_room=act['mix_room'],
                 max_rate=max(act[k+'_speed'] for k in ('rud','left','right')),
                 **{'ticks_'+k:x for k,x in switches(z,i).items()})
    score['height_metric'] = score['drop' if m=='final' else 'over']
    row = channels(z,i,v,m,n)
    before = {}
    for k in b:
        j = 301 if k=='obs' else 300 if k in ('raw','used','pre_gain') else 2401 if len(b[k])==9601 else 2400
        before[k] = abs(z[k][:j,i].astype(float)-b[k][:j,i]).max()
    assert not any(before.values()), before
    tables['prefix'].append(dict(**ident,**before))
    eps = {'E+':.01,'E-':-.01}.get(branch,0.)
    center = c.command(initial(v,m)).astype('f')[i].astype(float)
    ds = row['pre_gain_s'][2400:]-np.degrees(center[1])
    dd = row['pre_gain_d'][2400:]-np.degrees(center[2])
    perturb = row['used_s']-row['raw_s'] if branch in ('S0','Q') else eps*dd
    for sign,side in [(1,'L'),(-1,'R')]:
        trim = np.degrees(center[1]+sign*center[2])
        expected = trim+(1+sign*eps)*(ds+sign*dd)
        np.testing.assert_allclose(row['request_'+side][2400:],expected,rtol=0,atol=2e-6)
        score['decode_'+side] = abs(row['target_'+side]-row['request_'+side]).max()
    score['perturb_at'] = 5+abs(perturb[-len(ds):]).argmax()/480
    score['raw_s_at'] = 5+abs(row['raw_s'][2400:]).argmax()/480
    score['raw_d_at'] = 5+abs(row['raw_d'][2400:]).argmax()/480
    score['ulp_deg'] = np.degrees(np.spacing(abs(z['joint'][:,i,3:]).max()))
    score['ulp_z'] = np.spacing(abs(z['position'][:,i,2]).max())
    score['tail_used_peak'] = abs(row['used_s'][8160:]).max()
    score['tail_z_range'] = np.ptp(a.z[a.start>=17])
    score['tail_tas_range'] = np.ptp(a.tas[a.start>=17])
    if branch=='Q':
        assert abs(perturb).max()<=.0250000001
    score.update(delta_s=max(abs(perturb)),delta_d=max(abs(eps*ds)),
                 changes=np.count_nonzero(np.diff(row['used_s'][2400::8])),
                 tail_changes=np.count_nonzero(np.diff(row['used_s'][8160::8])),
                 tail_levels=len(np.unique(row['used_s'][8160::8])))
    tables['scores'].append(score)
    keys = list(row)
    mat = np.column_stack([x[:n] for x in row.values()])
    # Fractional trapezoids for states and exact zero-order holds for commands.
    states = np.array([len(x)>n for x in row.values()])
    y = np.vstack([mat,[x[-1] for x in row.values()]])
    def mean(l,r):
        val = average(y,l,r)
        js = np.arange(int(l),int(np.ceil(r)))
        val[~states] = (np.diff(np.r_[l,js[1:],r])@mat[js][:,~states])/(r-l)
        return val
    beats = np.array([mean(l,r) for l,r in zip(edges,edges[1:])])
    for k in ('cross','tas','z','roll'):
        np.testing.assert_allclose(beats[:,keys.index(k)],a[k],atol=1e-7)
    for j,x in enumerate(beats):
        tables['beats'].append(dict(**ident,beat=j+1,start=a.start[j],end=a.t[j],
                                    formal=formal[j],strict=strict[j],psi=a.psi[j],
                                    chi=a.chi[j],yaw_rate=a.rate[j],**dict(zip(keys,x))))
    for j in (96,240,480):
        tables['windows'].append(dict(**ident,window=f'mean{j/480:g}',t=5+j/480,
                                      **dict(zip(keys,mean(2400,2400+j)))))
    for j in (0,96,240,480):
        tables['windows'].append(dict(**ident,window=f't{j/480:g}',t=5+j/480,**dict(zip(keys,mat[2400+j]))))
    aligned = c.sections(z['phase'][2400:n+1,i])+2400
    for j in range(3):
        tables['windows'].append(dict(**ident,window=f'phase{j+1}',t=aligned[j+1]/480,
                                      **dict(zip(keys,mean(*aligned[j:j+2])))))
    for label,j in [('height',a.z.idxmin() if m=='final' else a.z.idxmax()),
                    ('loss',a.tas.idxmin()),('cross',a[a.start>=17].cross.abs().idxmax())]:
        tables['windows'].append(dict(**ident,window=label,t=a.t[j],**dict(zip(keys,beats[j]))))
    tables['windows'].append(dict(**ident,window='tail',t=a.t.iloc[-1],
                                  **dict(zip(keys,beats[a.start>=17].mean(0)))))
    return score,keys,mat[2400:],beats,a.t.to_numpy()


def signed_peak(x):
    return x[abs(x).argmax()]


def compare(results):
    base,keys,bt,bb,clock = results['B']
    limits = dict(height_metric=.10,loss=.040,cross_peak=.018,strict_since=base['period'])
    ident = dict(speed=base['speed'],case=base['case'])
    for name,(s,_,t,b,end) in results.items():
        info = dict(**ident,branch=name)
        if name!='B':
            row = dict(**info,period=base['period'],task=any(s[k]!=base[k] for k in
                       ('passed','safe','strict','event')) or s['margin']<0 or s['clip']>0)
            flags = []
            for k,limit in limits.items():
                d = s[k]-base[k]
                row.update({k:d,'abs_'+k:abs(d)})
                if abs(d)>limit:
                    flags.append(k)
            row['hits'] = ' '.join(flags)
            row['strict_beats'] = row['strict_since']/base['period']
            row['beat_count_delta'] = len(b)-len(bb)
            row['end_shift'] = max(abs(end[:min(len(b),len(bb))]-clock[:min(len(b),len(bb))]))
            # Compare the intersection of tail ordinals as a window diagnostic.
            common = min(len(bb),len(b))
            lo = max(len(bb)-base['count'],len(b)-s['count'])
            cross_col = keys.index('cross')
            row['shared_tail_cross'] = (max(abs(b[lo:common,cross_col]))-
                                        max(abs(bb[lo:common,cross_col])))
            row['resolution'] = 'clear'
            if not np.isfinite(row['strict_since']):
                row['resolution'] = 'no strict recovery'
            elif 'strict_since' in flags:
                # Flag a one-ordinal shift, or a recovered cross margin within
                # the published version-to-version beat discrepancy.
                j = np.argmin(abs(end-5-s['strict_since']))
                ref = np.argmin(abs(clock-5-base['strict_since']))
                gaps = pd.read_csv(R/'gaps.csv')
                gap = gaps[(gaps.speed==s['speed']) & (gaps.case==s['case']) &
                           (gaps.method=='beat') & (gaps.period=='all')].cross.item()
                row.update(ordinal_shift=j-ref,recovered_margin=.1-max(abs(b[j:,cross_col])),
                           version_cross=gap)
                if abs(j-ref)==1:
                    row['resolution'] = 'one beat boundary'
                elif row['recovered_margin']<=gap:
                    row['resolution'] = 'cross boundary'
            tables['pairs'].append(row)
        for j,k in enumerate(keys):
            x = t[:,j]
            d = x-bt[:len(x),j]
            count = min(len(bb),len(b))
            db = b[:count,j]-bb[:count,j]
            tables['channels'].append(dict(**info,channel=k,peak=signed_peak(x),
                sync=signed_peak(d),at=5+abs(d).argmax()/480,beat=signed_peak(db),
                ordinal=abs(db).argmax()+1,integral=d.sum()/480,IAE=abs(d).sum()/480,
                area=abs(x).sum()/480,extra_area=(abs(x)-abs(bt[:len(x),j])).sum()/480,
                TV=abs(np.diff(x)).sum(),extra_TV=abs(np.diff(x)).sum()-abs(np.diff(bt[:,j])).sum(),
                tail_sync=signed_peak(d[5760:])))
    if 'E+' not in results:
        return
    pos,neg = results['E+'],results['E-']
    for k in [*limits,'first','sustained']:
        p,n = pos[0][k],neg[0][k]
        tables['symmetry'].append(dict(**ident,method='score',channel=k,
                                      odd=(p-n)/2,even=(p+n)/2-base[k]))
    for j,method in [(2,'time'),(3,'beat')]:
        count = min(len(x[j]) for x in (pos,neg,results['B']))
        p,n,b = [x[j][:count] for x in (pos,neg,results['B'])]
        for k,odd,even in zip(keys,((p-n)/2).T,((p+n)/2-b).T):
            tables['symmetry'].append(dict(**ident,method=method,channel=k,
                odd=signed_peak(odd),even=signed_peak(even),odd_first=odd[0],even_first=even[0],
                odd_index=abs(odd).argmax(),even_index=abs(even).argmax()))


def run(speeds):
    for speed in speeds:
        for mode in ('final','ramp'):
            names = ['B','Q'] + (['S0','E+','E-'] if mode=='final' else [])
            runs = {key:read(speed,mode,key) for key in names}
            for i in range(len(c.CASES[mode])):
                compare({key:summarize(z,runs['B'],i,speed,mode,key) for key,z in runs.items()})
    jobs = pd.DataFrame(tables['jobs'])
    assert len(jobs)==5*len(speeds) and jobs.slots.sum()==9*len(speeds)
    assert not jobs.exit.any() and (jobs.steps==9600).all() and (jobs.ticks==1200).all()
    assert len(tables['pairs'])==9*len(speeds)
    assert len(tables['lag'])==24*len(speeds)
    for key,rows in tables.items():
        frame = pd.DataFrame(rows)
        if key=='beats':
            frame = frame[('speed case branch beat start end formal strict z tas cross psi chi yaw_rate vz roll pitch yaw p q r '
                           'raw_f raw_s raw_d used_s target_f target_s target_d actual_f actual_s actual_d').split()]
        frame.to_csv(D/(key+'.csv'),index=False,float_format='%.9g')


if __name__=='__main__':
    run([8.7,9.25])
