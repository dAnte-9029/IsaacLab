"""Score only the archived B. Compare shadows on the union of change times."""
from collections import defaultdict
from replay import D,CACHE,JOBS,OUT,c,np,pd,recent,dispatch,Pool
from mirror import R

CHANNELS = 'fsd'
MAIN = 'Si S Sh P Ph Pu Pl V50 V10 Vh SP J noS noP noV'.split()
LIMIT = np.degrees(.7105)


def runs(mask,edges):
    a,b = np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2).T
    return edges[a],edges[b]


def stats(t,end,x,y,line,valid,other):
    edges = np.r_[t,end]
    dt = np.diff(edges)
    delta = y-x
    j = abs(delta).argmax()
    hit = abs(delta)>=line
    a,b = runs(hit,edges)
    strong = abs(x)>=line
    added = abs(y)>=line
    reverse = strong&added&(x*y<0)
    r,s = runs(reverse,edges)
    def first(mask):
        return t[mask.argmax()] if mask.any() else np.nan
    return dict(sec=dt.sum(),both=dt@(valid&other),one=dt@(valid^other),neither=dt@(~valid&~other),
                first=first(abs(delta)>1e-9),over=first(hit),peak=delta[j],at=t[j],
                mean=dt@delta/dt.sum(),rms=np.sqrt(dt@delta**2/dt.sum()),iae=dt@abs(delta),
                above=dt@hit,longest=max(b-a,default=0),episodes=len(a),
                tv=abs(np.diff(delta)).sum(),targetTV=abs(np.diff(y)).sum(),
                weak=dt@(strong&~added),gone=dt@(strong&(abs(y)<1e-9)),
                reverse=dt@reverse,revMax=max(s-r,default=0),new=dt@(~strong&added))


def score(v,m,i,z,name,o,rows):
    y = c.state(z,i)
    n,event = c.censor(z['flags'][:,i],m!='base')
    assert event=='none' and n==len(y)-1
    edges = o['edges']*480
    beats = c.cycles(y,edges)
    beats['start'] = edges[:-1]/480
    turn = m=='final'
    angle,goal,*_ = c.reference(v,m,300)
    angle = angle[i]
    baseline = pd.read_csv(R/'scores.csv').set_index(['speed','case']).loc[v,c.CASES[m][i]]
    assert baseline.passed and baseline.safe
    for kind in ('avg','end'):
        a = beats.filter(regex='^'+kind+'_').rename(columns=lambda x:x.split('_',1)[1])
        a['start'],a['t'] = beats.start,beats.t
        a['rate'] = beats.dyaw/(a.t-a.start)
        a['cross'] = c.cross(a.x,a.y,angle,v)
        a['eh'],a['ev'] = a.z-goal,a.tas-v
        a['psi'],a['chi'] = [np.degrees(c.wrap(np.radians(x)-angle)) for x in (a.yaw,a.track)]
        start = 0 if m=='base' else 5
        a = a[a.start>=start]
        for label,b in [('tail',a[a.start>=(27 if not start else 17)]),('ten',a.tail(10))]:
            assert len(b)>= (10 if label=='ten' else 1)
            for k in ['eh','vz','ev','cross']:
                x = b[k]
                rows['tail'].append(dict(case=name,kind=kind,window=label,key=k,N=len(x),
                    mean=x.mean(),sd=x.std(ddof=0),peak=x.abs().max(),trend=np.polyfit(b.t,x,1)[0]))
        x = c.cross(y[start*480:,0],y[start*480:,1],angle,v)
        row = dict(case=name,kind=kind,event=event,valid=n/480,beats=len(a),last=a.t.iloc[-1],
                   period=(a.t-a.start).mean(),crossIAE=np.trapz(abs(x),dx=1/480),
                   drop=max(0,20-a.z.min()),overshoot=max(0,a.eh.max()),loss=max(0,-a.ev.min()),
                   dropAt=a.t[a.z.idxmin()],overAt=a.t[a.z.idxmax()],lossAt=a.t[a.ev.idxmin()])
        rows['motion'].append(row)
        if m=='base' or kind!='avg':
            continue
        result = c.assess(a,v,turn,True)
        assert result['passed'] and result['strict']
        np.testing.assert_allclose(result['strict_since'],baseline.strict_since,atol=1e-7)
        gate,tas,line,strict = c.bands(a,v,turn)
        for label,mask in [('formal',gate&tas&(line|turn)),('strict',strict)]:
            first,last = c.timing(a,mask)
            rows['recovery'].append(dict(case=name,gate=label,first=first,sustained=last,
                exits=sum(np.diff(mask.astype(int))<0),lastBad=a.t[~mask].max()-5,
                budget=12-last,passed=result['passed' if label=='formal' else 'strict']))
        limits = dict(eh=1 if turn else .5,ev=.1*v,psi=.5,chi=.2,cross=.10,rate=.3,vz=.10)
        if turn:
            limits['roll'] = 5
        for key,limit in list(limits.items())+([('psi',5)] if turn else [('vz',.2)]):
            tail = a[a.start>=17]
            j = tail[key].abs().idxmax()
            rows['margin'].append(dict(case=name,key=key,limit=limit,
                margin=limit-abs(a[key][j]),beatEnd=a.t[j],value=a[key][j]))


def analyze(job):
    v,m = job
    tables = defaultdict(list)
    z = c.read(OUT/f'{v}-{m}')
    for i,case in enumerate(c.CASES[m]):
        name = f'{v}-{case}'
        with np.load(CACHE/(name+'.npz')) as data:
            o = dict(data)
        score(v,m,i,z,name,o,tables)
        actions(name,v,m,o,tables)
    return tables


def actions(name,v,m,o,rows):
    q,trim,edges = o['q'],o['trim'][:3],o['edges']
    end = len(q)//60
    turn = m=='final'
    lines = [.045,.045,.25] if m=='ramp' else [.0075,.025,.25]
    valid = lambda k:o[k+'_win'][:,2].astype(bool)
    begin = q[valid('B')][0]
    windows = dict(wait=(0,begin),straight=(begin,5),post=(5,end),early=(5,5.2),one=(5,6))
    if turn:
        exit_t = q[(q>=5)&(abs(o['B_raw'][:,3])<6.5)][0]
        first = edges[edges>=5][0]
        phase = o["phase"]
        windows.update(firstBeat=(5,np.interp(phase[2400]+1,phase,np.arange(len(phase))/480)),
                       complete=(first,edges[edges>first][0]),cap=(5,exit_t),returning=(exit_t,17))
    if m=='ramp':
        level = q[o['h']==22][0]
        windows.update(ramp=(5,level),level=(level,17))
    windows['tail'] = (27 if m=='base' else 17,end)
    if m=='base':
        windows['ten'] = (0,10)
        windows['full'] = (0,30)
    for k in ['B']+MAIN:
        w = o[k+'_win']
        raw = o[k+'_raw']
        u = o[k+'_u']
        ok = valid(k)
        left,right = u[:,1]+u[:,2],u[:,1]-u[:,2]
        bank = abs(raw[:,3])>6.5
        mask = q>=5
        rows['branches'].append(dict(case=name,branch=k,first=q[ok][0],hall=o['hall'][0],
            locked=o['hall'][1],neither=sum(~ok&~valid('B')),one=sum(ok^valid('B')),both=sum(ok&valid('B')),
            leftErr=abs(w[ok,3]).max(),rightErr=abs(w[ok,4]).max(),
            minT=min(w[ok,1]-w[ok,0]),maxT=max(w[ok,1]-w[ok,0]),
            residual=np.nanmax(abs(o[k+'_terms'][:,:,5])),airMax=abs(o['airError']).max(),
            airWin=abs(o['air_obs']-o['V10_obs']).max(),bank=bank[mask].mean(),
            bankFlip=sum(bank!=(abs(o['B_raw'][:,3])>6.5)),
            fSat=(abs(raw[mask,0])>=.4).mean(),sSat=(abs(raw[mask,1])>=2).mean(),
            dSat=(abs(raw[:,2]+trim[2])>=LIMIT).mean(),
            mixSat=(abs(trim[1]+raw[:,1].clip(-2,2))+abs(u[:,2])>=LIMIT).mean(),
            leftRoom=LIMIT-max(abs(left)),rightRoom=LIMIT-max(abs(right))))
    timeline = {}
    def compare(label,k,ref='B',stage='target',clock=None,path=2):
        field = '_raw' if stage=='raw' else '_u'
        offset = 0 if stage=='raw' else trim
        x = o[ref+field][:,:3]-offset
        y = o[k+field][:,:3]-offset
        t = q
        j = np.arange(len(q))
        r = j
        if clock:
            msg,idx,physical,native = dispatch(end,clock=='Ch')
            effect = (msg,physical/480,native/480)[path]
            t = np.union1d(q,effect[effect<end])
            r = recent(q,t)
            p = recent(effect,t)
            j = idx[p.clip(0)]
            y = y[j]
            y[p<0] = 0
            x = x[r]
            held = o[k+field][j,:3].copy()
            held[p<0] = trim
            timeline[label] = np.c_[t,np.where(p<0,-1,j),held,np.where(p<0,np.nan,t-q[j])]
            for col,ch in enumerate(CHANNELS):
                peak = 300+abs(o[k+'_u'][300:,col]-trim[col]).argmax()
                matches = effect[(idx==peak)&(effect<end)]
                rows['delivery'].append(dict(case=name,branch=label,ch=ch,skip=len(q)-sum(effect<end),
                    start=effect[idx>=300][0]-5,firstIndex=idx[idx>=300][0],peakTick=peak,
                    delay=matches[0]-q[peak] if len(matches) else np.nan,
                    heldPeak=t[t>=5][abs(y[t>=5,col]).argmax()],ageMax=max(t-q[j]),waitMax=max(effect-q[idx]),
                    roundMax=max(effect-msg),steps9=sum(np.diff(physical)==9),steps10=sum(np.diff(physical)==10)))
        good,other = valid(ref)[r],valid(k)[j]
        if clock:
            other &= p>=0
        for win,(a,b) in windows.items():
            sl = slice(recent(t,a),np.searchsorted(t,b))
            times = t[sl].copy()
            times[0] = a
            for col,ch in enumerate(CHANNELS):
                rec = stats(times,b,x[sl,col],y[sl,col],lines[col],good[sl],other[sl])
                rows['actions'].append(dict(case=name,window=win,stage=stage,branch=label,ch=ch,
                                            start=a,end=b,**rec))
        if stage=='raw' or ref!='B':
            return
        # G upward correction while the B trailing mean descends above trim speed.
        obs = o['B_obs'][r]
        mask = (t>=5)&(obs[:,5]<0)&(obs[:,3]>v)
        need = mask&(x[:,1]>=lines[1])
        weak = need&(y[:,1]<lines[1])
        adverse = weak&(y[:,0]<x[:,0])
        dt = np.diff(np.r_[t,end])
        a,b = runs(adverse,np.r_[t,end])
        rows['sink'].append(dict(case=name,branch=label,sink=dt@mask,need=dt@need,weak=dt@weak,
            gone=dt@(need&(y[:,1]<=0)),reverse=dt@(need&(y[:,1]<=-lines[1])),
            lower=dt@adverse,lowerStrong=dt@(weak&(y[:,0]-x[:,0]<=-lines[0])),
            lowerTrim=dt@(weak&(y[:,0]<0)),first=a[0] if len(a) else np.nan,
            longest=max(b-a,default=0),minS=min(y[need,1],default=np.nan)))
        for col,ch in enumerate(CHANNELS):
            times = effect[effect<end] if clock else q
            samples = o[k+field][idx[effect<end],col] if clock else y[:,col]
            rates = abs(np.diff(samples))/np.diff(times)
            rows['slew'].append(dict(case=name,branch=label,ch=ch,
                                     maxSlope=max(rates,default=0),tv=abs(np.diff(y[t>=5,col])).sum()))
    for k in MAIN:
        for stage in ('raw','target'):
            compare(k,k,stage=stage)
    for label,k,ref in [('delay','S','Si'),('slow','V10','V50'),('round','P','Pu'),
                        ('lag','Pl','P'),('scalar','J','SP'),('air','air','V10')]:
        compare(label,k,ref)
    for label,k in [('C','B'),('Ch','B'),('JC','J'),('restoreS','noS'),('restoreP','noP'),
                    ('restoreV','noV'),('SPC','SP')]:
        for path,suffix in enumerate(('msg','','native')):
            if path!=1 and label not in ('C','JC','Ch'):
                continue
            compare(label+suffix,k,clock='Ch' if label=='Ch' else 'C',path=path)
    np.savez(CACHE/(name+'_held.npz'),**timeline)


def save(df,name):
    df.to_csv(D/(name+'.csv'),index=False,float_format='%.7g')


def main():
    with Pool(6) as pool:
        results = pool.map(analyze,JOBS)
    for table in results[0]:
        df = pd.DataFrame(sum([r[table] for r in results],[]))
        if table=='actions':
            df.to_csv(CACHE/'actions.csv',index=False)
            save(df[(df.stage=='raw')&(df.window=='post')&df.branch.isin(['S','P','V10','J'])],'raw')
            primary = df[(df.stage=='target')&df.branch.isin(['Si','S','P','V50','V10','C','J','JC'])]
            save(primary[primary.window=='post'],'post')
            save(df[(df.window=='post')&(df.stage=='target')][
                ['case','branch','ch','peak','at','iae','above','longest','weak','reverse','new']],'effects')
            save(primary[primary.branch.isin(['S','P','V10','C','J','JC'])][
                ['case','window','start','end','branch','ch','iae','longest','peak','above']],'windows')
        else:
            save(df,table)


if __name__=='__main__':
    main()
