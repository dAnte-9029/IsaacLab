import sys
from register import HERE
from model import ar,np,pd,ip,avg,grid,nodes,trend
from phase import split,diagnostics,thin
from study import protection
sys.path.insert(0,str(HERE.parent/'2026-12-29-fwc-s08-t01-r01'))
from score import measure
from readout import deg,trap


def record(c,r):
    path,src,t,_ = c['w']
    fields = list(dict.fromkeys([src,'timestamp_us','xyz[1]']))
    z = pd.read_parquet(path,columns=fields,filters=[(src,'>=',int(t[0])),(src,'<=',int(t[-1]))])
    assert np.array_equal(z[src],t)
    return z['xyz[1]'].to_numpy(float),(z.timestamp_us.values-r.t)*1e-6


def scenario(loc,i):
    for wind in ('Wt','Wbeta'):
        nm = ar.branch(loc[i,wind,0],'M' if wind=='Wt' else '4')
        for rud in (10,-10):
            branches = {'G'+k:ar.branch(loc[i,wind,rud],k) for k in '0M4'}
            yield wind+str(rud),dict(NM=nm,**branches)


def thin_slope(m,p):
    w,q,e,x = m.args
    a,b = max(w[0],e[0]),min(w[-1],e[-1])
    lo,hi = ip([a,b],e,x)
    span = min(1,hi-lo-1)
    # Keep original brackets of both paired endpoints before decimation.
    ends = ip([hi-span-1,hi-1,hi-span,hi],x,e)
    def keep(t):
        j = t.searchsorted(ends)
        return np.unique(np.r_[thin(t,p),j,j-1].clip(0,len(t)-1))
    i,j = keep(w),keep(e)
    return trend(w[i],q[i],e[j],x[j],span)[0]


def scores(m,r,c,loc,review):
    t,e,x,a,b,B = review
    y,pub = record(c,r)
    data = dict(q=ip(grid,t,y))
    for k,fields in [("p","vx vy vz"),("q","q[1] q[2] q[3] q[0]"),("w","xyz[0] xyz[2]")]:
        path,src,ts,n = c[k]
        cols = fields.split()
        frame = pd.read_parquet(path,columns=[src]+cols,filters=[(src,">=",int(ts[0])),(src,"<=",int(ts[-1]))])
        assert np.array_equal(frame[src],ts)
        vals = frame[cols].values.astype(float)
        if k=="q":
            data["quat"] = vals[n-1]
            vals = np.unwrap(ar.R.from_quat(vals).as_euler("xyz"),axis=0)
        vals = ar.interp(ts,vals,r.t+grid*1e6)
        if k=="w":
            data["p"],data["r"] = vals.T
        else:
            data["vel" if k=="p" else "ang"] = vals
    d = diagnostics(m,t,y,pub,review)
    aj = split(m,t,y,m.J)
    aq = split(m,t,y)
    shift = -m.b*m.mid
    shape = -m.b*(aj['U']-m.mid)
    step = m.b*m.J/2
    assert np.max(abs(np.diff([aj[k] for k in 'HICL'])-[shift,shape,step]))<1e-11
    curve = m.at(grid)
    del curve['U']
    assert abs(curve['C'][0]-curve['L'][0])<1e-12
    assert np.max(abs(curve['Lc']-curve['Cc']-m.b*grid))<1e-12
    for name,val in [('hold',m.mu),('init',m.mu+shift),('zero',0.)]:
        curve[name] = np.full_like(grid,val)
        aj[name] = aq[name] = val
    seam = m.y[0]-m.y[-1]
    jc = seam+m.b*np.ptp(m.u)
    seams = []
    for h in m.seams:
        j = grid.searchsorted(h)
        for k in 'HICL':
            left,right = m.at(h,h-1e-9)[k],m.at(h,h+1e-9)[k]
            assert abs(right-left-(seam if k in 'HI' else jc))<1e-9
            err = curve[k]-data['q']
            seams.append(dict(name=k,pos=h,left=left,right=right,jump=abs(right-left),
                              adjacent=deg*trap(err[j-1:j+1],dx=1/480),
                              localRMSE=np.sqrt(np.mean(err[j-1:j+1]**2))))
    clock = d['D']
    v = nodes(0,.5,np.unique(np.r_[m.v,m.v-1,ip(e,grid,m.v),ip(e,grid,m.v)-1]))
    drift = ip(ip(v+1,m.v,grid),e,x)-ip(ip(v,m.v,grid),e,x)-1
    info = dict(b=m.b,tb=m.tb,opp=m.b1*m.b2<0,spread=abs(m.b1-m.b2),
                shift=shift,shape=shape,step=step,jH=abs(seam),jC=abs(jc),
                pClose=m.x[-1]-1,ratioDiff=1/m.x[-1]-1,
                drift=avg(v,drift),maxDrift=max(abs(drift)),offset=(m.psi[0]-r.phi+.5)%1-.5,
                residual=clock['obs']-d['E']['obs'],template=d['E']['C'],
                delay=clock['dt']-d['E']['dt'],anchor=ip(0,t,y)-m.q0,
                quadrant=int(m.psi[0]%1*4),gain=clock['gain'],obs=clock['obs'],pred=clock['L'],
                mass=d['Dstart']['mass'] if 'Dstart' in d else 0,
                contribution=d['Dstart']['mass']*d['Dstart']['obs'] if 'Dstart' in d else 0)
    w,q,et,xx = m.args
    span = min(1,ip(min(et[-1],w[-1]),et,xx)-ip(max(et[0],w[0]),et,xx)-1)
    info['rawPair'] = span
    for p in [0,1]:
        bt = thin_slope(m,p)
        info['db'+str(p)] = bt-m.b
        dd = d['Dthin'+str(p)]
        info['thinGain'+str(p)] = abs(dd['obs'])-abs(dd['obs']-bt*dd['dt'])
    j = nodes(0,m.J)
    def jm(z):
        return avg(j,ip(j,grid,z))
    common,axes,angles = [],[],[]
    for case,branches in scenario(loc,r.Index):
        gm = branches['GM']
        assert np.array_equal(m.psi,gm['turn'])
        if not common:
            change = np.diff(gm['tape'][30:,0])
            active = change[abs(change)>1e-6]
            info.update(motor=np.ptp(gm['tape'][30:,0]),reverse=bool((active[1:]*active[:-1]<0).any()))
        for k,z in (curve|{k:g['q'] for k,g in branches.items()}).items():
            base = branches.get(k,gm)
            u = measure(z,data,base,dict(q0=m.q0),-1)
            f = u['500']
            angles.append(dict(case=case,name=k,pitch=f['pitch'],closure=f['closure'],pure=f['pure']))
            if k in branches:
                axes.append(dict(case=case,name=k,**protection(base,data,240),
                                 speed=np.linalg.norm(base['vel'][-1])-np.linalg.norm(data['vel'][-1])
                                 -np.linalg.norm(base['vel'][0])+np.linalg.norm(data['vel'][0])))
            elif case!='Wt10':
                continue
            row = dict(case=case if k in branches else 'shared',name=k,
                       J=aj.get(k,jm(z))-aj['Y'],J480=jm(z)-jm(data['q']),
                       Q=f['Q'],star=f['star'],late=u['late']['Q'],change=f['meanDiff'],
                       raw=f['raw'],inc=f['inc'],jump=z[0]-m.q0,
                       coarse=deg*trap((z-data['q'])[::2],dx=1/240)-f['Q'],
                       split=deg*.5*(aq.get(k,avg(grid,z))-aq['Y'])-f['Q'])
            if B is not None:
                row['B'] = avg(B,ip(B,grid,z)-ip(B,t,y))
            common.append(row)
    return d,info,common,axes,angles,seams
