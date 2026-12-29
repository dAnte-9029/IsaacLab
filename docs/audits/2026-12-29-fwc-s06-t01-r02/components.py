from replay import *
from scipy.interpolate import CubicSpline

def cumulative(x):
    return np.concatenate([np.zeros_like(x[:1]),x.cumsum(0)*dt])

def contrast(x,y):
    A,B=x['A'][:,None],y['A'][:,None]
    mean=(A+B)/2
    force=x['f']-y['f']
    load=group(cross((x['r']+y['r'])/2,force))
    arm=group(cross(x['r']-y['r'],(x['f']+y['f'])/2))
    couple=group(x['c']-y['c'])
    proj=mv(A-B,(x['b'][:,:,3:]+y['b'][:,:,3:])/2)
    terms=np.stack([proj]+[mv(mean,z) for z in (load,arm,couple)],2)
    dw=x['w']-y['w']
    close(terms.sum(2),dw[:,:,3:],atol=1e-10)
    return dw,terms

def compare(key,o,ys,data,states):
    axes=sign[:,None]*o['ax']*[1,1,-1]
    right=axes[:,1]
    def project(w):
        return np.stack([w[...,:3]@axes[:,0],w[...,:3]@axes[:,2],w[...,3:]@right],-1)
    def calc(i):
        L=(ys[0]['L']+ys[i]['L'])/2
        dw,terms=contrast(data[0],data[i])
        alt=(dw+np.concatenate([dw[1:],dw[-1:]]))/2
        loads=cumulative(np.stack([dw,alt],2))
        I=project(loads)
        K=loads[...,3:]
        q=(L[:,None,None]*K).sum(-1)
        splitQ=(L[:,None,None]*cumulative(terms)).sum(-1)
        return L,I,K,q,splitQ,terms
    result=[calc(i) for i in (1,2,3)]
    L,I,K,q,sq,terms=result[0]
    pairI=cumulative(np.stack([project(x['w']) for x in data[:2]],2))
    projF=mv((data[0]["A"]-data[1]["A"])[:,None],(data[0]["b"][:,:,:3]+data[1]["b"][:,:,:3])/2)
    projJ=cumulative(projF@axes[:,[0,2]])
    err=[x['w'][:,:8].sum(1)-y['net'] for x,y in zip(data,ys)]
    errI=sum(cumulative(abs(project(e))) for e in err[:2])
    errQ=sum((abs(L)*cumulative(abs(e[:,3:]))).sum(1) for e in err[:2])
    # Recover interval means using exactly the load weights, including fractional endpoints.
    def context(z,x):
        return np.c_[z['joint'][:-1],z['joint_velocity'][:-1],z['euler'][:-1]*sign,
            -z['omega'][:-1,1],(z['link_velocity'][:-1]+o['wind']*sign)@axes,
            z['body_velocity'][:-1],x['flow'].reshape(240,-1)]
    env=cumulative(np.stack([context(z,x) for z,x in zip(states,data)][:2],1))
    phase=np.unwrap(states[0]['phase'])/(2*np.pi)
    for i,mode in [(2,"N"),(3,"S")]:
        x,y=data[0],data[i]
        vertical=x["w"][:,:,2]-y["w"][:,:,2]
        projection=mv((x["A"]-y["A"])[:,None],(x["b"][:,:,:3]+y["b"][:,:,:3])/2)[:,:,2]
        for end in [48,96,144,192,240]:
            v=vertical[:end].sum(0)*dt
            tables["bias"].append(dict(**key,mode=mode,step=end,wing=v[:2].sum(),tail=v[2:7].sum(),
                hull=v[7],projection=projection[:end,:8].sum()*dt,body=v[:8].sum()-projection[:end,:8].sum()*dt,
                total=ys[0]["I"][end,2]-ys[i]["I"][end,2]))
    for name,(a,b) in intervals(o).items():
        row=next(r for r in reversed(tables['segments']) if r['span']==name and r['day']==key['day'] and r['wind']==key['wind'])
        if not row['gate'] or not row['covered']:
            continue
        s=span(a,b)
        def change(x):
            u,v=at(x,[a,b])
            return v-u
        def integral(x):
            return deg*np.trapz(at(x,s),s,axis=0)
        def metrics(v):
            l,i,k,r,_,_=v
            Q=integral(r)
            prior=np.einsum('i,pji->pj',integral(l),at(k,a))
            return np.concatenate([change(i),Q[...,None],prior[...,None],(Q-prior)[...,None]],2)
        x,n,h=map(metrics,result)
        raw=x[:,0]
        cost=change(errI)
        floor=integral(errQ)
        budget=next(r for r in reversed(tables["bounds"]) if r["span"]==name and r["kind"]=="num" and r["day"]==key["day"] and r["wind"]==key["wind"])
        floor=max(floor,budget["initial"])
        cost=np.maximum(cost,sum(abs(change(project(y["eps"]))) for y in ys[:2]))
        num=np.maximum.reduce([abs(x[:,1]-raw),abs(n[:,0]),np.broadcast_to(np.r_[cost,floor,floor,2*floor],raw.shape)])
        num[:,3]=np.maximum(num[:,3],abs(raw[:,3]-deg*simpson(at(q[:,:,0],s),x=s,axis=0)))
        num[:,3]=np.maximum(num[:,3],abs(raw[:,3]-deg*CubicSpline(t,q[:,:,0]).integrate(a,b)))
        sample=abs(h[:,0])
        g=integral(sq)
        def moment_terms(v):
            w=v[-1]@right
            return change(cumulative(w)),change(cumulative((w+np.concatenate([w[1:],w[-1:]]))/2))
        (km,ka),(kn,_),(ks,_)=map(moment_terms,result)
        uk=np.maximum(np.maximum(abs(km-ka),abs(kn)),cost[2])
        altTerms=cumulative((terms+np.concatenate([terms[1:],terms[-1:]]))/2)
        ds=abs(g-integral((L[:,None,None]*altTerms).sum(-1)))
        ug=np.maximum.reduce([ds,abs(integral(result[1][4])),abs(g-deg*simpson(at(sq,s),x=s,axis=0)),np.full_like(g,floor)])
        sg=abs(integral(result[2][4]))
        close(g.sum(1),raw[:,3],atol=1e-8)
        fb=raw[:8].sum(0)
        assert abs(fb[3]-row['feedback'])<=floor+1e-8
        prefix=dict(**key,span=name)
        tables['sumcheck'].append(dict(**prefix,Qerror=fb[3]-row['feedback'],Qfloor=floor,
            **dict(zip(['Xerror','Uerror','Kerror'],fb[:3]-change(project(ys[0]['I']-ys[1]['I']))))))
        for j,part in enumerate(names):
            values=dict(**prefix,item=part)
            for tag,d in [('',raw),('u',num),('s',sample)]:
                values.update(zip([tag+c for c in ['X','U','K','Q','prior','new']],d[j]))
            if j>=8:
                values.update(zip("FX FU FK RX RU RK".split(),change(pairI)[j].ravel()))
                if name in ['early','mid','main','beat']:
                    tables['strips'].append(values)
                continue
            values.update(zip('projection load arm couple'.split(),g[j]))
            for tag,d in [("u",ug),("s",sg)]:
                values.update(zip([tag+k for k in "projection load arm couple".split()],d[j]))
            for tag,d in [("",km),("u",uk),("s",abs(ks))]:
                values.update(zip([tag+k for k in "Kproj Kload Karm Kcouple".split()],d[j]))
            values.update(zip('FX FU FK RX RU RK'.split(),change(pairI)[j].ravel()))
            px,pu=change(projJ)[j]
            values.update(Xproj=px,Uproj=pu,Xload=raw[j,0]-px,Uload=raw[j,1]-pu)
            tables['parts'].append(values)
        for mode,v in zip('FR',change(env)/(b-a)):
            vals=dict(**prefix,mode=mode,phase0=at(phase,a)%1,turns=change(phase))
            vals.update(zip('L R rudder left right dL dR drudder dleft dright roll pitch yaw q front lateral up airX airY airZ'.split(),v[:20]))
            for part,u in zip(parts[2:7],v[20:].reshape(5,6)):
                vals.update(zip([part+k for k in ['X','Y','Z','Raw','Eff','Pa']],u))
            tables['flow'].append(vals)
        if name=='beat':
            hc=harmonic(o,{k:q[:,j,0] for j,k in enumerate(parts)},a,b)
            for k,(mu,z) in hc.items():
                tables['phase'].append(dict(**prefix,item=k,mean=mu,re=z.real,im=z.imag))
