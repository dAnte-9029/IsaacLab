"""Paired C1C evaluation. Export angles in degrees, phase in turns."""
from collections import defaultdict
from online import *
import pandas as pd

c = r.c
tables = defaultdict(list)
labels = ['f','s','d','rud','L','R']



def add(table,ident,**row):
    tables[table].append(dict(**ident,**row))


def longest(mask):
    k = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return max(k[1::2]-k[::2],default=0)


def gates(a,v,m,score,ident):
    a['ev'] = a.tas-v
    a['s'] = (a.left+a.right)/2
    a['d'] = (a.left-a.right)/2
    tail = a[a.start>=(27 if m=='base' else 17)]
    for label,x in [('tail',tail),('ten',a.tail(10))]:
        for k in 'eh ev cross psi chi roll rate vz f s d left right'.split():
            y = x[k]
            add('tails',ident,window=label,key=k,n=len(y),bias=y.mean(),std=y.std(ddof=0),
                peak=y.abs().max(),trend=np.polyfit(x.t,y,1)[0] if len(y)>1 else np.nan)
    if m=='base':
        for end in (10,30):
            group = a[(a.t<=end)&(a.start>=end-3)]
            for k,l in [('cross',.1),('psi',.5),('chi',.2),('ev',.1),('eh',.1),('vz',.05)]:
                y = group[k].abs()
                j = y.idxmax()
                add('straight_margin',ident,horizon=end,key=k,limit=l,margin=l-y[j],
                    value=a[k][j],start=a.start[j],end=a.t[j],n=len(y),outside=sum(y>l))
        return
    for entry in a.itertuples():
        if 10.5<=entry.t<=17.6 or 8.5<=entry.t<=9.7:
            add('boundary',ident,**{k:getattr(entry,k) for k in
                'start t eh ev cross psi chi roll rate vz'.split()})
    turn = m=='final'
    gate,tas,line,strict = c.bands(a,v,turn)
    req = gate & tas if turn else gate & tas & line
    limits = [('eh',1 if turn else .5),('ev',v*.1),('psi',.5),('chi',.2),
              ('cross',.1),('rate',.3),('vz',.1)]+([('roll',5),('psi',5)] if turn else [('vz',.2)])
    for k,l in limits:
        x = tail[k].abs()
        j = x.idxmax()
        add('margin',ident,key=k,limit=l,margin=l-x[j],value=a[k][j],start=a.start[j],
            end=a.t[j],n=len(x),outside=sum(x>l),binding=sum(x==x[j]))
    if turn:
        for limit in (.19,.20,.21):
            adjacent = req & (abs(a.cross)<=.10) & (abs(a.psi)<=.5) & (abs(a.chi)<=limit)
            adjacent &= (abs(a.rate)<=.3) & (abs(a.vz)<=.10)
            add('adjacent',ident,chi=limit,sustained=c.timing(a,adjacent)[1],
                outside=sum(~adjacent[a.start>=17]))
    for label,mask in [('formal',req),('strict',strict)]:
        first,sust = c.timing(a,mask)
        bad = a[~mask]
        add('recovery',ident,gate=label,first=first,sustained=sust if score['safe'] else np.nan,
            lastBad=bad.t.iloc[-1]-5 if len(bad) else np.nan,
            exits=sum(np.diff(mask.astype(int))<0),missing=not np.isfinite(sust),
            censored=score['event']!='none',budget=12-sust,prev=bool(mask[a.start<17].iloc[-1]),
            tailStart=tail.start.iloc[0],tailN=len(tail),outside=sum(~mask[a.start>=17]),
            passed=score['passed' if label=='formal' else 'strict'])


def expand(u):
    return np.c_[u,u[:,1]+u[:,2],u[:,1]-u[:,2]]


def metrics(x,hz):
    dx = np.diff(x)
    return dict(tv=sum(abs(dx)),rms=np.mean((dx*hz)**2)**.5,peak=max(abs(dx))*hz)


def costs(z,b,ident,v,m,i,end):
    native = b.startswith('JC')
    q = np.arange(len(z['raw']))
    pub,src,_,recv = r.dispatch(len(q)//60) if native else (q/60,q,q*8,q*8)
    trim = r.initial(v,m)[i,9:]
    calc = expand(r.units(z.get('calc',z['request'][::8])[:,i]))
    raw = z['raw'][:,i,:3].copy()
    if b=='B':
        raw[:,1:] *= -1
    demand = expand(np.c_[raw+trim[:3],np.full(len(q),trim[3])])
    actual = np.degrees(z['joint'][:,i,2:].astype(float))
    R,L,H = actual.T
    act = np.c_[z['frequency'][:,i],(L+H)/2,(L-H)/2,R,L,H]
    phase = np.unwrap(z['phase'][:,i].astype(float))/(2*np.pi)
    gov = z['governed'][:,i,None].astype(float)
    rate = abs(z['joint_velocity'][:,i,2:].astype(float))
    n = int(end*480)
    received = expand(r.units(z['request'][::8,i]))
    np.testing.assert_array_equal(received[recv//8],calc[src])
    times = np.arange(len(act))/480
    for layer,t,x,hz in [('raw',q/60,demand,60),('calc',q/60,calc,60),
                         ('sent',pub,calc[src],50 if native else 60),
                         ('recv',recv/480,received[recv//8],60),('gov',times,gov,480),
                         ('actual',times,act,480),('sync',times[::8],act[::8],60),
                         ('phase',times,phase[:,None],480)]:
        state = layer in ('actual','sync','phase','gov')
        ids = np.flatnonzero((t>=5)&((t<=end) if state else (t<end)))
        for j,y in enumerate(x.T):
            ch = 'turns' if layer=='phase' else labels[j]
            a = y[ids]
            row = metrics(a,hz)
            if layer=='recv':
                dt = np.diff(t[ids])
                row.update(rms=np.sqrt(np.mean((np.diff(a)/dt)**2)),peak=max(abs(np.diff(a)/dt)))
            near = limited = bound = np.nan
            if ch=='f':
                near = np.mean(abs(a-trim[0])>=.4-1e-6)
                limited = z['limited'][2400:n,i].mean() if state else np.mean(abs(np.diff(a)/np.diff(t[ids]))>=2-1e-5)
            elif ch in ('rud','L','R','s','d'):
                near = np.mean(c.LIM-abs(a)<=.5) if j>=3 else np.mean(
                    c.LIM-np.max(abs(x[ids,4:]),axis=1)<=.5)
                if state:
                    rj = rate[ids,j-3] if j>=3 else rate[ids,1:].max(1)
                    limited = np.mean(rj>=10-1e-5)
                else:
                    limited = np.mean(abs(np.diff(a)/np.diff(t[ids]))>=np.degrees(10)-1e-4)
            if layer=='actual':
                scale = max(abs(a)) if j!=1 and j!=2 else abs(x[ids,4:]).max()
                bound = len(a)*np.spacing(np.float32(scale if not j else np.radians(scale)))*(1 if not j else 180/np.pi)
            add('cost',ident,end=end,layer=layer,ch=ch,**row,tvSec=row['tv']/(end-5),
                jump=a[0]-y[ids[0]-1],near=near,limited=limited,ulpBound=bound)
    return calc,received,act,phase


def evaluate(job):
    v,m,b = job.split('-')
    v = float(v)
    path = r.OUT/f'{v}-{m}' if b=='B' else ROOT/job
    z = c.read(path)
    baseline = r.c.read(r.OUT/f'{v}-{m}') if b!='B' else z
    for i,case in enumerate(c.CASES[m]):
        ident = dict(slot=f'{v}-{case}',branch=b)
        out = defaultdict(list)
        score = c.evaluate(z,v,m,i,out)
        add('ledger',ident,path=str(path/'run.npz'),index=i,**score)
        if b=='B':
            old = pd.read_csv(r.D.with_name('2026-12-28-fwc-s03-t03-r02')/'scores.csv')
            ref = old[(old.speed==v)&(old.case==case)].iloc[0]
            for key in ('passed','safe','event','count','drop','loss','cross_peak','strict_since'):
                if key in score:
                    if isinstance(score[key],(float,np.floating)):
                        np.testing.assert_allclose(score[key],ref[key],atol=1e-7)
                    else:
                        assert score[key]==ref[key]
        for an in ('actuators','straight','switch'):
            if out[an]:
                row = out[an][0]
                if an=='actuators':
                    row = {k:x for k,x in row.items() if '_raw_' not in k}
                add(an,ident,**row)
        a = pd.DataFrame(out['beats'])
        gates(a,v,m,score,ident)
        n = int(round(480*score['valid']))
        if m=='base':
            costs(z,b,ident,v,m,i,min(30,n/480))
        calc,rec,act,ph = costs(z,b,ident,v,m,i,min(20,n/480))
        if b=='B':
            cache = np.load(r.CACHE/(ident['slot']+'.npz'))
            truth,obs = cache['B_u'],cache['B_obs']
            valid = obs[:,3]>0
        else:
            truthfile = np.load(path/'truth.npz')
            truth,obs = r.units(truthfile['u'][:,i]),truthfile['obs'][:,i]
            valid = z['window'][:,i,2]>0
        y = c.state(z,i)
        angle = c.reference(v,m,300)[0][i]
        cross = c.cross(*y[:,:2].T,angle,v)
        cross[:2400] = y[:2400,1]
        motion = np.c_[y[:,[2,15,5,6]],cross,act[:,:3],ph,z['governed'][:,i]]
        if m=='final':
            sign = np.sign(angle)
            def peak_t(y,hz):
                return np.argmax(sign*y[5*hz:6*hz,2])/hz
            peak = peak_t(rec,60)
            d = sign*(act[2400:2880,2]-rec[299,2])
            add('rise',ident,exitCap=(np.flatnonzero(abs(z['raw'][:,i,3])>6.5)[-1]+1)/60,
                calcPeak=peak_t(calc,60),recvPeak=peak,actPeak=peak_t(act,480),
                lagToPeak=peak_t(act,480)-peak,half=np.flatnonzero(d>=abs(rec[300,2]-rec[299,2])/2)[0]/480,
                peakChange=max(d),maxGap=max(abs(act[2400:2880,2]-rec[300:360,2].repeat(8))))
        key = ident['slot'],b
        store[key] = dict(a=a,state=y,score=score,motion=motion,calc=calc,rec=rec,truth=truth,
                          obs=obs,v=v,m=m,ident=ident,n=n,raw=z['raw'][:,i])
        first = np.flatnonzero(valid)[0]
        if b!='B':
            assert np.array_equal(z['request'][::8,i],z['calc'][z['source'][:,i],i])
            cache = np.load(r.CACHE/(ident['slot']+'.npz'))
            where = np.flatnonzero(np.any(rec[:,:3]!=cache['B_u'][:,:3],axis=1))
            k = where[0]
            for field in ('phase','velocity','joint','position','history'):
                np.testing.assert_array_equal(z[field][:8*k+1,i],baseline[field][:8*k+1,i])
            pre = pd.read_csv(D/'pre.csv',float_precision='round_trip')
            assert k/60==pre[(pre.slot==ident['slot'])&(pre.branch==b)].firstReceived.iloc[0]
            goal = z['target'][:,i]
            request = z['request'][:,i]
            error = abs(goal-np.c_[request[:,0],request[:,3],request[:,1]+request[:,2],request[:,1]-request[:,2]])
            assert error.max()<1e-6
            add('integrity',ident,steps=n,decisions=len(rec),equalThrough=k/60,
                decodeHz=error[:,0].max(),decodeRad=error[:,1:].max(),invalid=sum(~valid),
                firstAction=np.flatnonzero(np.any(rec!=rec[0],axis=1))[0]/60)

        add('startup',ident,valid=first/60,initialHeight=y[0,2]-20,initialSpeed=y[0,15]-v,
            **{f'{ch}_{k}':u[j] for k,u in [('init',rec[0]),('valid',rec[first]),('pre',rec[299]),
                                           ('switch',rec[300])] for j,ch in enumerate(labels[:3])})

store = {}


def split(x,ref):
    n = min(x['n'],ref['n'])
    ident = x['ident']
    ticks = np.arange(n)//8
    def series(u):
        return u[ticks,:3]
    rec,calc,truth,base = map(series,[x['rec'],x['calc'],x['truth'],ref['rec']])
    sent = calc
    if ident['branch'].startswith('JC'):
        sent = x['calc'][(np.arange(n)*50//480)*60//50,:3]
    terms = [calc-truth,sent-calc,rec-sent,truth-base]
    residual = abs(rec-base-sum(terms)).max(axis=0)
    assert max(residual)<1e-11
    # Continuous event union for publication before native reception.
    union = np.union1d(np.arange(0,n,8)/480,np.arange((n*50+479)//480)/50)
    ids = np.rint(union*300).astype(int)
    q = ids//5
    holds = x['calc'][ids//6*60//50,:3] if ident['branch'].startswith('JC') else x['calc'][q,:3]
    terms = [x['calc'][q,:3]-x['truth'][q,:3],holds-x['calc'][q,:3],x['rec'][q,:3]-holds,
             x['truth'][q,:3]-ref['rec'][q,:3]]
    total = x['rec'][q,:3]-ref['rec'][q,:3]
    residual = np.maximum(residual,abs(total-sum(terms)).max(axis=0))
    assert max(residual)<1e-11
    duration = np.diff(np.r_[union,n/480])
    output = ROOT/'diagnostics'
    output.mkdir(exist_ok=True)
    np.savez(output/(ident['slot']+'-'+ident['branch']+'.npz'),seconds=union,
             observe=terms[0],sent=holds,send=terms[1],accept=terms[2],history=terms[3],total=total)
    for j,ch in enumerate('fsd'):
        d = rec[:,j]-base[:,j]
        idx = np.flatnonzero(d)
        row = dict(ch=ch,residual=residual[j],first=idx[0]/480 if len(idx) else np.nan)
        for k,u in zip(['observe','send','accept','history','restricted','total'],terms+[sum(terms[:3]),total]):
            y = u[union>=5,j]
            row[k+'IAE'] = abs(y)@duration[union>=5]
            row[k+'Peak'] = max(abs(y))
            row[k+'TV'] = abs(np.diff(y)).sum()
        add('decomp',ident,**row)
    if x['m']!='final':
        return
    t = np.arange(n)/480
    trim = ref['rec'][0,1]
    for source,u,baseline in [('own',x,truth),('B',ref,base)]:
        for kind,(speed,w) in [('instant',u['motion'][:n,1:3].T),('mean',u['obs'][ticks][:,[3,5]].T)]:
            need = (t>=5)&(speed>x['v'])&(w<0)&(baseline[:,1]-trim>=.025)
            s = rec[:,1]-trim
            weak = need&(s<.025)
            df = rec[:,0]-baseline[:,0]
            lower = weak&(df<0)
            add('sink',ident,source=source,kind=kind,need=sum(need)/480,weak=sum(weak)/480,
                lost=sum(need&(s<=0))/480,reverse=sum(need&(s<=-.025))/480,
                weakLower=sum(lower)/480,longest=longest(lower)/480,
                lower=sum(need&(df<=-.0075))/480,minS=min(s[need],default=np.nan))
    for row in pd.read_csv(r.D/'episodes.csv').itertuples():
        if row.case==ident['slot']:
            j = slice(round(row.start*480),round(row.end*480))
            add('episodes',ident,start=row.start,end=row.end,minS=min(rec[j,1]-trim),
                minTruth=min(truth[j,1]-trim),minB=min(base[j,1]-trim),
                minDf=min(rec[j,0]-base[j,0]),maxDf=max(rec[j,0]-base[j,0]))


def pair(x,ref):
    n = min(x['n'],ref['n'])
    ident = dict(**x['ident'],ref=ref['ident']['branch'])
    b = store[ident['slot'],'B']
    m = x['m']
    sx,sr = x['score'],ref['score']
    a = b['a']
    period = np.median(a.t-a.start)
    row = {k:sx[k]-sr[k] for k in ('drop','loss','cross_peak','roll','raw_drop','raw_loss','eh_peak')}
    if m!='base':
        row.update(strictDiff=sx['strict_since']-sr['strict_since'],formalDiff=sx['sustained']-sr['sustained'],
                   strictFlip=sx['strict']!=sr['strict'])
    row.update(period=period,flip=sx['passed']!=sr['passed'],safeFlip=sx['safe']!=sr['safe'],
               overshoot=max(0,x['a'].eh.max())-max(0,ref['a'].eh.max()))
    row['trigger'] = (row['flip'] or row['safeFlip'] or row.get('strictFlip',False)
                      or abs(row['drop'])>=.1 or abs(row['overshoot'])>=.1 or abs(row['loss'])>=.04
                      or abs(row['cross_peak'])>=.018 or abs(row.get('strictDiff',0))>period)
    add('pairs',ident,**row)
    X,Y = x['motion'][:n+1],ref['motion'][:n+1]
    time = np.arange(n+1)/480
    B = b['motion']
    cycle = np.interp(B[2400,8]+1,B[:,8],np.arange(len(B))/480)
    end = n/480
    windows = [('pre',0,5),('on',5,5.2),('cycle',5,cycle),('second',5,6),
               ('all',5,20),('tail',end-3,end)]
    if m=='final':
        exit_t = np.flatnonzero(abs(b['raw'][:,3])>6.5)[-1]/60+1/60
        trough = a.t[a.z.idxmin()]
        windows += [('cap',5,exit_t),('before',exit_t-period,exit_t),('after',exit_t,exit_t+period),
                    ('dip',trough-period,trough+period),('capture',exit_t,17)]
    if m=='ramp':
        windows += [('slope',5,643/60),('level',643/60,17),('bend',643/60-period,643/60+period)]
    if m=='base':
        windows += [('long',5,30)]
    if m=='final' and ident['ref']=='B':
        # Compare with common B beat boundaries, solely as a timing diagnostic.
        from c1a_math import average, point
        for entry in a[a.t.between(13.7,17.6)].itertuples():
            start,stop = entry.start*480,entry.t*480
            y = x['state']
            mean = average(y,start,stop)
            angle = np.radians(entry.heading)
            add('common',ident,t=entry.t,cross=c.cross(mean[0],mean[1],angle,x['v']),
                chi=mean[17]-entry.heading,psi=mean[8]-entry.heading,
                rate=(point(y,stop)[8]-point(y,start)[8])/(entry.t-entry.start),
                roll=mean[6],vz=mean[5],tas=mean[15],eh=mean[2]-20)
    for name,l,h in windows:
        lo,hi = int(np.ceil(l*480)),min(int(np.ceil(h*480)),n)
        if lo>=hi:
            continue
        j = np.arange(lo,hi)
        U,V = X[j],Y[j]
        d = U-V
        ph = U[:,8]
        good = (ph>=Y[0,8])&(ph<=Y[-1,8])
        dp = U[good]-np.stack([np.interp(ph[good],Y[:,8],col) for col in Y.T],axis=1)
        q = j//8
        target = x['rec'][q,:3]-ref['rec'][q,:3]
        lag = U[:,7]-x['rec'][q,2]
        lagB = V[:,7]-ref['rec'][q,2]
        w = dict(window=name,start=l,end=hi/480,crossIAE=abs(U[:,4]).sum()/480,
                 crossDiff=(abs(U[:,4])-abs(V[:,4])).sum()/480,
                 cap=np.mean(abs(x['raw'][q,3])>6.5),capDiff=np.mean(abs(x['raw'][q,3])>6.5)-np.mean(abs(ref['raw'][q,3])>6.5),
                 dOver=longest(abs(target[:,2])>=.25)/480,dActualOver=longest(abs(d[:,7])>=.25)/480,
                 lagIAE=abs(lag).sum()/480,lagDiff=(abs(lag)-abs(lagB)).sum()/480,
                 lagPeak=max(abs(lag)),lower=min(U[:,0]),upper=max(U[:,0]),speedMin=min(U[:,1]),
                 rollMax=max(abs(U[:,3])),minDelta=min(U[:,0])-min(V[:,0]),
                 maxDelta=max(U[:,0])-max(V[:,0]),speedDelta=min(U[:,1])-min(V[:,1]),
                 rollDelta=max(abs(U[:,3]))-max(abs(V[:,3])))
        for k,col,pcol in zip('z tas vz roll cross f s d phase gov'.split(),d.T,dp.T):
            w[k+'Peak'] = col[abs(col).argmax()]
            w[k+'Phase'] = pcol[abs(pcol).argmax()]
        for k,col in zip('fsd',target.T):
            w[k+'Target'] = col[abs(col).argmax()]
        w['lagSigned'] = np.mean(lag)
        w['actDIAE'] = abs(d[:,7]).sum()/480
        w['targetDIAE'] = abs(target[:,2]).sum()/480
        w['sActualTV'] = abs(np.diff(U[:,6])).sum()
        w['fActualTV'] = abs(np.diff(U[:,5])).sum()
        add('windows',ident,**w)


def main(jobs):
    for v,m in r.JOBS:
        evaluate(f'{v}-{m}-B')
    for job in jobs:
        evaluate(job)
    for (slot,b),x in store.items():
        if b=='B':
            continue
        ref = store[slot,'B']
        split(x,ref)
        pair(x,ref)
        if b in ('JC50','J'):
            pair(x,store[slot,'JCnative'])
    for key,rows in tables.items():
        df = pd.DataFrame(rows)
        if key=='cost':
            idx = ['slot','end','layer','ch']
            base = df[df.branch=='B'].set_index(idx)
            for k in ['tv','tvSec','rms','peak','near','limited','jump']:
                df[k+'Diff'] = df[k]-base[k].reindex(pd.MultiIndex.from_frame(df[idx])).values
        df.to_csv(D/(key+'.csv'),index=False,float_format='%.9g')


if __name__=='__main__':
    main(GROUPS)
