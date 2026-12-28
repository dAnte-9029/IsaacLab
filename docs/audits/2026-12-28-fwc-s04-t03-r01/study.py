"""Only new slots go through C1C evaluation. Archived scores are read verbatim."""
import json
import pandas as pd
from online import D, ROOT, GROUPS, np, r
from collections import defaultdict
from analysis import c, add, gates, pair, costs, expand, longest, tables, store, labels

OLD = D.with_name('2026-12-28-fwc-s04-t02-r01')


def previous(name):
    return pd.read_csv(OLD/(name+'.csv'))


def reference(row):
    v,i,b = row.speed,row['index'],row.branch
    m = 'final' if row.case in ('left','right') else row.case
    from pathlib import Path
    z = c.read(Path(row.path).parent)
    y = c.state(z,i)
    edges = c.sections(z['phase'][:,i])
    a = c.cycles(y,edges).rename(columns=lambda k:k.removeprefix('avg_'))
    a['start'] = edges[:-1]/480
    a = a[a.start>=(0 if m=='base' else 5)].copy()
    angle,goal,_,_ = c.reference(v,m,300)
    a['heading'] = np.degrees(angle[i])
    a['eh'] = a.z-goal
    cross = c.cross(*y[:,:2].T,angle[i],v)
    cross[:2400] = y[:2400,1]
    L,H = np.degrees(z['joint'][:,i,3:].astype(float)).T
    phase = np.unwrap(z['phase'][:,i].astype(float))/(2*np.pi)
    motion = np.c_[y[:,[2,15,5,6]],cross,z['frequency'][:,i],(L+H)/2,(L-H)/2,phase,z['governed'][:,i]]
    obs = np.load(r.CACHE/(row.slot+'.npz'))['B_obs'] if b=='B' else z['obs'][:,i]
    store[row.slot,b] = dict(a=a,state=y,score=row,motion=motion,rec=expand(r.units(z['request'][::8,i])),
        obs=obs,v=v,m=m,ident=dict(slot=row.slot,branch=b),n=round(row.valid*480),raw=z['raw'][:,i])
    if b in ('JC50','JCnative','J'):
        diagnostics(z,i,row.slot,b)


def diagnostics(z,i,slot,b):
    q = np.arange(len(z['raw']))/60
    win = z['window'][:,i]
    ok = win[:,2]>0
    times = np.arange(len(z['velocity']))/480
    speed = np.linalg.norm(z['velocity'][:,i].astype(float),axis=1)[:,None]
    mean = r.integral(times,speed,win[ok,0],q[ok],True)[:,0]
    ids,t,pub = r.clock(len(q)//60,50 if b in ('JC50','SPCnative') else 10,.000492 if b=='SPCnative' else 0)
    age = q[ok]-ids[r.recent(pub,q[ok])]/480
    value = r.integral(pub,speed[ids],win[ok,0],q[ok])[:,0]
    np.testing.assert_allclose(value,z['obs'][ok,i,3],atol=1e-10,rtol=0)
    for end in ([20,30] if len(q)==1800 else [20]):
        j = (q[ok]>=5)&(q[ok]<end)
        e = (value-mean)[j]
        add('speed',dict(slot=slot,branch=b),end=end,age=age[j].mean(),maxAge=max(age[j]),
            bias=e.mean(),rms=np.mean(e**2)**.5,peak=max(abs(e)),tv=abs(np.diff(e)).sum())


def evaluate(job):
    v,m,b = job.split('-')
    v = float(v)
    path = ROOT/job
    z = c.read(path)
    baseline = r.c.read(r.OUT/f'{v}-{m}')
    for i,case in enumerate(c.CASES[m]):
        ident = dict(slot=f'{v}-{case}',branch=b)
        out = defaultdict(list)
        score = c.evaluate(z,v,m,i,out)
        add('ledger',ident,path=str(path/'run.npz'),index=i,**score)
        for an in ('actuators','straight','switch'):
            if out[an]:
                row = out[an][0]
                if an=='actuators':
                    row = {k:x for k,x in row.items() if '_raw_' not in k}
                add(an,ident,**row)
        a = pd.DataFrame(out['beats'])
        gates(a,v,m,score,ident)
        n = int(round(480*score['valid']))
        diagnostics(z,i,ident["slot"],b)
        margins(a,v,m,ident)
        # T02 costs selects the dispatch clock by prefix. Keep ident unchanged.
        route = "JCnative" if b=="SPCnative" else b
        if m=='base':
            costs(z,route,ident,v,m,i,min(30,n/480))
        calc,rec,act,ph = costs(z,route,ident,v,m,i,min(20,n/480))
        for end in ([20,30] if m=="base" else [20]):
            sl = slice(2400,480*end)
            add("limits",ident,end=end,clipped=z["clipped"][sl,i].any(1).mean(),
                governor=z["limited"][sl,i].mean(),bank=np.mean(abs(z["raw"][300:60*end,i,3])>=6.5),
                fSat=np.mean(abs(z["raw"][300:60*end,i,0])>=.4),
                sSat=np.mean(abs(z["raw"][300:60*end,i,1])>=2))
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



def split(x,ref):
    n = min(x['n'],ref['n'])
    ident = x['ident']
    ticks = np.arange(n)//8
    def series(u):
        return u[ticks,:3]
    rec,calc,truth,base = map(series,[x['rec'],x['calc'],x['truth'],ref['rec']])
    sent = calc
    if ident['branch'].startswith('SPC'):
        sent = x['calc'][(np.arange(n)*50//480)*60//50,:3]
    terms = [calc-truth,sent-calc,rec-sent,truth-base]
    residual = abs(rec-base-sum(terms)).max(axis=0)
    assert max(residual)<1e-11
    # Continuous event union for publication before native reception.
    union = np.union1d(np.arange(0,n,8)/480,np.arange((n*50+479)//480)/50)
    ids = np.rint(union*300).astype(int)
    q = ids//5
    holds = x['calc'][ids//6*60//50,:3] if ident['branch'].startswith('SPC') else x['calc'][q,:3]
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
                kept=sum(need&~weak)/480,negative=sum(need&(s<0))/480,relativeLower=sum(need&(df<0))/480,
                lost=sum(need&(s<=0))/480,reverse=sum(need&(s<=-.025))/480,
                weakLower=sum(lower)/480,longest=longest(lower)/480,
                lower=sum(need&(df<=-.0075))/480,minS=min(s[need],default=np.nan))
    for row in pd.read_csv(r.D/'episodes.csv').itertuples():
        if row.case==ident['slot']:
            j = slice(round(row.start*480),round(row.end*480))
            add('episodes',ident,start=row.start,end=row.end,minS=min(rec[j,1]-trim),
                minTruth=min(truth[j,1]-trim),minB=min(base[j,1]-trim),
                minDf=min(rec[j,0]-base[j,0]),maxDf=max(rec[j,0]-base[j,0]))


def margins(a,v,m,ident):
    if m=='base':
        limits = [('cross',.1),('psi',.5),('chi',.2),('ev',.1),('eh',.1),('vz',.05)]
    else:
        turn = m=='final'
        limits = [('eh',1 if turn else .5),('ev',v*.1),('psi',.5),('chi',.2),
                  ('cross',.1),('rate',.3),('vz',.1)]+([('roll',5),('psi',5)] if turn else [('vz',.2)])
    for end in ([10,30] if m=='base' else [20]):
        x = a[a.t<=end]
        for label,y in [('tail',x[x.start>=end-3]),('ten',x.tail(10))]:
            assert len(y)
            if end==10:
                for key in "eh ev cross psi chi roll rate vz f s d left right".split():
                    values = y[key]
                    add("tails",ident,window=label+"@10",key=key,n=len(y),bias=values.mean(),
                        std=values.std(ddof=0),peak=values.abs().max(),trend=np.polyfit(y.t,values,1)[0])
            for k,l in limits:
                j = y[k].abs().idxmax()
                add('room',ident,horizon=end,window=label,key=k,limit=l,margin=l-abs(y[k][j]),
                    start=y.start[j],end=y.t[j],value=y[k][j],n=len(y))


def boundary():
    from c1a_math import average, point
    for (slot,b),x in store.items():
        if x['v']!=9.25 or x['m']!='final':
            continue
        for clock,base in [('own',x),('common',store[slot,'B'])]:
            values = []
            for e in base['a'].itertuples():
                y = x['state']
                a,t = e.start*480,e.t*480
                if t>len(y)-1:
                    continue
                mean = average(y,a,t)
                angle = np.radians(e.heading)
                values.append(dict(start=e.start,t=e.t,cross=c.cross(mean[0],mean[1],angle,9.25),
                    chi=mean[17]-e.heading,psi=mean[8]-e.heading,
                    rate=(point(y,t)[8]-point(y,a)[8])/(e.t-e.start),
                    roll=mean[6],vz=mean[5],tas=mean[15],eh=mean[2]-20))
            data = pd.DataFrame(values)
            ident = dict(slot=slot,branch=b,clock=clock)
            for row in values:
                if 13.45<=row['t']<=16.6:
                    add('critical',ident,**row)
            gate,tas,_,strict = c.bands(data,9.25,True)
            cross = data.cross.abs()<=.1
            other = gate & tas & (data.psi.abs()<=.5) & (data.rate.abs()<=.3) & (data.vz.abs()<=.1)
            for limit in (.19,.20,.21):
                chi = data.chi.abs()<=limit
                mask = other & chi & cross
                if limit==.20 and clock=='own':
                    np.testing.assert_allclose(c.timing(data,mask)[1],x['score']['strict_since'],atol=1e-6)
                zone = data.t.between(14,15.2)
                add('threshold',ident,limit=limit,cross=c.timing(data,cross)[1],
                    course=c.timing(data,chi)[1],strict=c.timing(data,mask)[1],
                    peak=data.chi[zone].abs().max(),iae=abs(x['motion'][2400:9600,4]).sum()/480)


def main():
    for _,row in previous('ledger').iterrows():
        reference(row)
    for job in GROUPS:
        evaluate(job)
    for row in tables['ledger']:
        slot,b = row['slot'],row['branch']
        x = store[slot,b]
        split(x,store[slot,'B'])
        refs = ['B','JCnative']
        if x['m']=='final':
            refs += ['JC50'] if b=='SPCnative' else ['V10']
        for ref in refs:
            pair(x,store[slot,ref])
            other = store[slot,ref]
            h = min(x["n"],other["n"])//8
            k = np.flatnonzero(np.any(x["rec"][:h]!=other["rec"][:h],axis=1))[0]
            np.testing.assert_array_equal(x["state"][:8*k+1],other["state"][:8*k+1])
            tables["pairs"][-1].update(firstRequest=k/60,eventFlip=x["score"]["event"]!=other["score"]["event"])
            tables["pairs"][-1]["trigger"] |= tables["pairs"][-1]["eventFlip"]
    boundary()
    for name,rows in tables.items():
        df = pd.DataFrame(rows)
        if name=='cost':
            idx = ['slot','end','layer','ch']
            old = previous(name)
            for b in ['B','JCnative']:
                base = old[old.branch==b].set_index(idx)
                for k in ['tv','tvSec','rms','peak','near','limited','jump']:
                    df[k+'Diff'+b] = df[k]-base[k].reindex(pd.MultiIndex.from_frame(df[idx])).values
        df.to_csv(D/(name+'.csv'),index=False,float_format='%.10g')


if __name__=='__main__':
    main()
