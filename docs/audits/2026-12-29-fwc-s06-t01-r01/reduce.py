from account import *
from bounds import resolution
from figures import figures

def process(n,w):
    label = f'D{n}{w}'
    key = dict(day=label[:2],wind='Wt' if w=='t' else 'Wbeta')
    o,F,R,N,S = [dict(np.load(work/(label+k+'.npz'))) for k in ['D','F','R30','N30','S30']]
    axes = sign[:,None]*o['ax']*[1,1,-1]
    D = dict(q=o['w'][:,1],r=o['w'][:,2],ang=o['ang'],v=o['v']*sign)
    f,r,nat,sam = [measure(z,o) for z in [F,R,N,S]]
    for z in [N,R,S]:
        close(z['phase'],F['phase'],atol=1e-6)
        close(z['decoded'],F['decoded'],atol=2e-6)
        close(z['joint'][0],F['joint'][0],atol=1e-6)
    pseudo = dict(q=-S['goal'][:,4],r=-S['goal'][:,5],ang=S['sample_angle']*sign,
                  v=S['goal'][:,:3]+o['wind']*sign)
    pairs = [pair(f,y,d) for y,d in [(r,D),(nat,f),(sam,pseudo)]]
    bad = np.flatnonzero((abs(nat['actual'][:,:3])>.01).any(1)|(abs(nat['actual'][:,3:])>.002).any(1))
    end = t[bad[0]] if len(bad) else np.inf
    close(F["velocity"],F["link_velocity"]+mv(f["A"],cross(F["omega"],com[0])),atol=4e-6)
    close(F["root_com"],F["position"]+mv(f["A"],com[0]),atol=2e-5)
    clocks(key,o,reference(n,o),F,R)
    tables['audit'].append(dict(**key,branch='M' if w=='t' else '4',degrees=o['delta'].item(),
        NloadF=peak(N["total"][:,:3]-F["total"][:,:3]),NloadT=peak(N["total"][:,3:]-F["total"][:,3:]),
        wingD=peak(R["joint"][:,:2]-F["joint"][:,:2]),servoD=peak(R["joint"][:,2:]-F["joint"][:,2:]),
        wingRateD=peak(R["joint_velocity"][:,:2]-F["joint_velocity"][:,:2]),
        servoRateD=peak(R["joint_velocity"][:,2:]-F["joint_velocity"][:,2:]),
        **dict(zip(['windN','windE','windD'],o['wind'])),sampleEnd=S['end'].item(),
        firstFail=end if np.isfinite(end) else np.nan,
        C=peak(f['C']+F['position']-F['system_com']),P=peak(f['P']-F['momentum']-m*o['wind']*sign),
        rawQ=peak(r['qraw']),rawH=peak(r['Hraw']),loadJ=peak(r['loadErr'][:,:3]),loadK=peak(r['loadErr'][:,3:]),
        Njoint=peak(N['joint']-F['joint']),Ndj=peak(N['joint_velocity']-F['joint_velocity']),
        Rjoint=peak(R['joint']-F['joint']),Rdj=peak(R['joint_velocity']-F['joint_velocity']),
        Rv=peak(R['link_velocity']-R['goal'][:,:3]),Rw=peak(R['omega']-R['goal'][:,3:]),
        Nv=peak(N['link_velocity']-F['link_velocity']),Nw=peak(N['omega']-F['omega']),
        mirror=peak(F['joint'][:,:2].sum(1)),mirrorRate=peak(F['joint_velocity'][:,:2].sum(1)),
        limited=F['limited'].sum(),turns=np.ptp(F['phase'])/(2*np.pi)))
    W,Q,V,L = pairs[0]
    for name,(a,b) in intervals(o).items():
        s = span(a,b)
        row = dict(**key,span=name,a=a,b=b,gate=int(b<end),covered=int(b<=S['end']))
        def change(x):
            y = at(x,[a,b])
            return y[1]-y[0]
        def vec(x):
            return np.r_[change(x[:,:3])@axes,change(x[:,3:])@axes]
        def saveitem(item,x):
            tables['impulse'].append(dict(**row,item=item,**dict(zip('front right up roll pitch yaw'.split(),vec(x)))))
        for model,y in [('F',f),('R',r)]:
            for k in ['state','I','gravity','tailI','eps','need']:
                saveitem(model+k,y[k])
            for k in ["spin","orbit"]:
                saveitem(model+k,np.c_[np.zeros_like(y[k]),y[k]])
        saveitem("RbaseOther",r["I"]-r["left"]-r["right"]-r["gravity"]-r["tailI"])
        saveitem("fixedF",np.c_[f["eps"][:,:3],f["fixed"]])
        saveitem("fixedR",np.c_[r["eps"][:,:3],r["fixed"]])
        for k in ['actual','left','right']:
            saveitem('R'+k,r[k])
        for k,x in W.items():
            if k not in ['initial','eps','minus']: saveitem(k,x)
        for point,ts in [("start",a),("end",b)]:
            tables["rates"].append(dict(**row,point=point,**{k:at(q,ts).item() for k,q in Q.items()},
                qF=at(f["q"],ts).item(),qR=at(r["q"],ts).item(),qD=at(D["q"],ts).item()))
        for mode,(wi,qi,vi,li),d,y in zip('RNS',pairs,[D,f,pseudo],[r,nat,sam]):
            if mode=='S' and not row['covered']: continue
            g,h,j = integrals(qi,s)
            angle = angles(f,d,s)
            close(g['dq'],angle['Q'],atol=1e-10)
            kin = dict(cut=qi['dq'][0]*(b-a)*deg,carry=(at(qi['dq'],a)-qi['dq'][0])*(b-a)*deg,
                       inside=g['dq']-j['dq'],qStart=at(qi['dq'],a).item(),qEnd=at(qi['dq'],b).item(),
                       deltaEnd=(at(qi['dq'],b)-qi['dq'][0]).item())
            speed = {k:change(x)@axes for k,x in vi.items()}
            speed = {k+axis:val[i] for k,val in speed.items() for i,axis in [(0,'X'),(2,'U')]}
            before = {k+'Prior':deg*np.trapz(at(li,s)@at(wi[k][:,3:],a),s)
                      for k in ['minus','feedback','net','body','arm','proj','tail']}
            prior = {**before,**{k+'New':g[k]-x for key2,x in before.items() for k in [key2[:-5]]}}
            result = dict(**row,**angle,**kin,**g,**speed,**prior)
            if mode=='R':
                tables['segments'].append(result)
                tables['start'].append(dict(**row,**j))
                tables['checks'].append(dict(**row,
                    **{model+k:peak(at(z[k],s)-at(z[k],a)) for model,z in [('F',f),('R',r)]
                       for k in ["fixed","qext"]},
                    FJ=peak(change(f["eps"][:,:3])),FK=peak(change(f["eps"][:,3:])),
                    FqPeak=peak(at(f["qext"],s)),RqPeak=peak(at(r["qext"],s)),
                    NQ=angles(nat,f,s)["Q"],Ntheta=angles(nat,f,s)["theta"],
                    RminusTargetQ=deg*np.trapz(at(r["q"]+R["goal"][:,4],s),s),
                    NpeakJ=peak(at(nat['actual'][:,:3],s)),NpeakK=peak(at(nat['actual'][:,3:],s)),
                    Jbalance=peak(change(y['eps'][:,:3])),Kbalance=peak(change(y['eps'][:,3:])),
                    qRaw=peak(at(y['qraw'],s)),restartQ=peak(at(nat['q']-f['q'],s))))
            else:
                for k in ['minus','feedback','net']:
                    result.update({k+axis:value for axis,value in zip(['Jx','Jy','Ju','Kx','Ky','Ku'],vec(wi[k]))})
                tables['controls'].append(dict(**result,mode=mode))
            if mode=='R' and name=='beat':
                harmonics = harmonic(o,dict(qF=f['q'],qD=D['q'],qR=r['q'],**qi),a,b)
                for k,(mu,z) in harmonics.items():
                    tables['beats'].append(dict(**row,item=k,mean=mu,re=z.real,im=z.imag,amp=abs(z),
                                               angle=np.angle(z,deg=True),phaseD=np.angle(z/harmonics['qD'][1],deg=True)))
        sensitivity(row,n,o,f,R,r,s)
        resolution(row,s,pairs,f,r,nat,sam,axes,D,pseudo)
    plotdata[label] = (Q,f,D,W,axes)

plotdata = {}


if __name__=='__main__':
    for n in range(1,7):
        for w in 'tb':
            process(n,w)
    for name,values in tables.items():
        pd.DataFrame(values).to_csv(out/(name+'.csv'),index=False,float_format='%.10g')
    figures(plotdata)
