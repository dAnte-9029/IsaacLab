"""D2 archive only. All internal cross products in world FLU."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
SRC = OUT.with_name("2026-12-28-fwc-s03-t03-r02")
DATA = Path("logs/fwc_r02/support")
NAMES = "threeA natA natA_high_M natA_high_S M_off S_off".split()
BODIES = "base_link left_tail left_wing right_tail right_wing rudder".split()
DT = 1/480
O = np.array([1., 0., 20.])
SIGN = np.array([1,1,1,1,-1,1])
AXES = "X Y Z roll up yaw".split()
CROSS = np.cross
close = np.testing.assert_allclose


def rot(q):
    return Rotation.from_quat(np.roll(q,-1,-1).reshape(-1,4)).as_matrix().reshape(*q.shape[:-1],3,3)


def mv(r,v):
    return (r @ v[...,None])[...,0]


def join(a,b):
    return np.concatenate([a,b],axis=-1)


def shift(w,arm):
    return join(w[...,:3],w[...,3:]+CROSS(arm,w[...,:3]))


def sample(x,t,quad=False):
    i=int(t)
    f=t-i
    v=x[i]+f*(x[i+1]-x[i])
    if quad and f:
        v=v+f*(f-1)/2*(x[i+1]-2*x[i]+x[i-1])
    return v


def integral(x):
    return np.concatenate([np.zeros_like(x[:1]),np.cumsum(x,axis=0)*DT])


def require(z):
    for key in ("bpos bvel bframe bomega bquat link link_com link_quat parts total phase t "
                "frequency joint joint_velocity position velocity quat omega history momentum system_com "
                "contact_force wind flags clipped limited").split():
        if key not in z or not np.isfinite(z[key]).all():
            raise ValueError("missing/nonfinite "+key)


def archive():
    meta=json.loads((DATA/'plant.json').read_text())
    assert (DATA/'DONE').read_text()=='G actual_joint_position'
    assert max(np.loadtxt(DATA/'errors'))<1e-5
    assert meta['body']==BODIES and meta['ids']==[0,2,4] and meta['old']['dt']==DT
    table=pd.read_csv(SRC/'branches.csv')
    assert list(table.name)==NAMES
    z={k:v.astype(float) for k,v in np.load(DATA/'run.npz').items()}
    require(z)
    assert not any(z[k].any() for k in 'contact_force wind flags clipped limited'.split())
    close(z['t'].T,np.tile(np.arange(417)*DT,(6,1)),atol=1e-14)
    close(z['frequency'],3.601909,atol=1e-6)
    close(np.rad2deg(z['joint'][0,:,2:]),np.stack([table.rud,table.s+table.d,table.s-table.d],1),atol=1e-4)
    ph=np.unwrap(z['phase'],axis=0)
    close(ph,np.tile(ph[:,0,None],(1,6)),rtol=0,atol=0)
    assert np.all(np.diff(ph[:,0])>0) and ph[0,0]==0
    edges=np.r_[1.,np.interp(2*np.pi*np.array([.25,.5,1,2,3]),ph[:,0],np.arange(len(ph)))]
    for k in 'position velocity quat omega joint joint_velocity phase frequency history bvel bomega bframe'.split():
        close(z[k][0,2:4],z[k][0,4:],atol=3e-6,rtol=0)
    p=z['bpos']-np.array(meta['origins'])[:,None,:]
    close(p[0,2:4],p[0,4:],atol=4e-6,rtol=0)
    m=np.array(meta['mass'])
    r=rot(z['bframe'])
    c=np.array(meta['com'])
    local=rot(np.roll(c[:,3:],1,-1))
    close(r@local,rot(z['bquat']),atol=6e-7)
    close(p[:,:,0],z['position']+mv(r[:,:,0],c[0,:3]),atol=4e-6,rtol=0)
    I=np.array(meta['inertia']).reshape(-1,3,3)
    principal=local.transpose(0,2,1)@I@local
    close(principal,np.eye(3)*principal,atol=1e-11)
    P=m[:,None]*z['bvel']
    G=(p*m[:,None]).sum(2)/m.sum()
    close(P.sum(2),z['momentum'],atol=1e-12)
    close(G,z['system_com'],atol=3e-6)
    spin=mv(r@I@r.swapaxes(-1,-2),z['bomega'])
    orbit=CROSS(p-G[:,:,None],P-m[:,None]*P.sum(2)[:,:,None]/m.sum())
    body=join(spin,orbit)
    H=join(P.sum(2),(spin+orbit).sum(2))
    fixed=join(P.sum(2),(spin+CROSS(p-O,P)).sum(2))
    close(fixed,shift(H,G-O),atol=1e-12)

    ids=meta['ids']
    close(z['link_com'],z['bpos'][:-1,:,ids],atol=0,rtol=0)
    close(z['link_quat'],z['bframe'][:-1,:,ids],atol=0,rtol=0)
    R=r[:-1,:,0]
    def world(q,w):
        return join(mv(q,w[...,:3]),mv(q,w[...,3:]))
    raw=world(r[:-1,:,ids],z['link'])
    base=p[:-1,:,0]
    arm=base-G[:-1]
    atbase=shift(raw,p[:-1,:,ids]-base[:,:,None])
    parts=world(R[:,:,None],z['parts'])
    close(parts[:,:,:2],atbase[:,:,1:],atol=1e-5)
    close(parts[:,:,2:].sum(2),raw[:,:,0],atol=2e-6)
    F=np.zeros_like(base)
    F[...,0]=table.Fx
    F[...,2]=table.Fz
    pure=-R[...,1]*table.My.to_numpy()[None,:,None]
    transfer=CROSS(-arm,F)
    sup=join(F,transfer+pure)
    aero=world(R,z['total'])
    close(atbase.sum(2)-aero,sup,atol=1.5e-5)
    zero=F*0
    weight=zero+m.sum()*np.array(meta['gravity'])
    loads=dict(left=atbase[:,:,1],right=atbase[:,:,2],tail=parts[:,:,2],
               drag=raw[:,:,0]-parts[:,:,2]-sup,force=join(F,zero),
               transfer=join(zero,transfer),couple=join(zero,pure))
    W={k:shift(v,arm) for k,v in loads.items()}
    W['gravity']=join(weight,zero)
    W['net']=shift(atbase.sum(2),arm)+W['gravity']
    close(sum(list(W.values())[:-1]),W['net'],atol=1e-13)
    W['fixed']=shift(atbase.sum(2),base-O)+shift(W['gravity'],G[:-1]-O)
    close(W['fixed'],shift(W['net'],G[:-1]-O),atol=1e-12)
    # Sensitivity only: advance relative lever arms half a step.
    mid={}
    for k in loads:
        j={"left":2,"right":4}.get(k,0)
        mid[k]=shift(W[k],np.diff(p[:,:,j]-G,axis=0)/2)
    mid["gravity"]=W["gravity"]
    mid["net"]=sum(mid.values())
    # Nested diagnostics, never add again to net.
    for dst in (W,mid):
        dst["wing_local"]=join(zero,raw[:,:,1:,3:].sum(2))
        dst["wing_arm"]=join(zero,(dst["left"]+dst["right"]-dst["wing_local"])[...,3:])
    joint_gap=np.rad2deg(z["joint"][:401,4:,2:]-z["joint"][:401,2:4,2:])
    print("max actual joint gap deg",abs(joint_gap).max(axis=(0,2)))
    angles=Rotation.from_quat(np.roll(z['quat'],-1,-1).reshape(-1,4)).as_euler('xyz',degrees=True).reshape(417,6,3)
    state=np.stack([-angles[...,1],-z['omega'][...,1],z['position'][...,2],
                    z['velocity'][...,0],z['velocity'][...,2],G[...,2]],-1)
    for row in pd.read_csv(SRC/'release.csv').itertuples():
        i=NAMES.index(row.branch)
        t=edges[[0,3,4,5][row.beat]]
        close(t*DT,row.time,atol=1e-9)
        close(sample(state[:,i]-state[:,i-2],t)[:5],[row.theta,row.q,row.h,row.vx,row.vz],atol=2e-7)
    print('edges',edges,'max support check',abs(atbase.sum(2)-aero-sup).max(axis=(0,1)))
    return edges,state,H,fixed,body,W,mid


def groups(v):
    return dict(wing=v['left']+v['right'],tail=v['tail'],drag=v['drag'],
                support=v['force']+v['transfer'],couple=v['couple'])


def decision(g,variants,u):
    resolved=[k for k,v in g.items() if abs(v)>3*u]
    order=lambda x: sorted(x,key=lambda k:-abs(x[k]))
    a,b=order(g)[:2]
    stable=all(order(x)[:2]==[a,b] and all(x[k]*g[k]>0 for k in resolved) for x in variants)
    return '|'.join(resolved) or '-',a if stable and a in resolved and abs(g[a])-abs(g[b])>2*u else '-'


def windows(edges,state,H,fixed,body,W,mid):
    J={k:integral(v)*SIGN for k,v in W.items()}
    K={k:integral(v)*SIGN for k,v in mid.items()}
    H=H*SIGN
    fixed=fixed*SIGN
    body=body*np.tile(SIGN[3:],2)
    A=integral((state[1:]+state[:-1])/2)
    def area(t):
        i=int(t)
        return A[i]+(t-i)*DT*(state[i]+sample(state,t))/2
    closure,detail,states,screen=[],[],[],[]
    for mode in ['segment','cumulative']:
        for n,b in enumerate(edges):
            a=edges[n-1] if mode=='segment' and n else 0.
            def delta(x,q=False):
                return sample(x,b,q)-sample(x,a,q)
            h=delta(H)
            j={k:delta(v) for k,v in J.items()}
            alts=[{k:delta(v,True) for k,v in J.items()},{k:delta(v) for k,v in K.items()}]
            res=h-j['net']
            fo=delta(fixed)
            fr=fo-j['fixed']
            db=delta(body)
            for i,name in enumerate(NAMES+['M','S']):
                pair=i>=6
                def pick(x):
                    return x[i-2]-x[i-4] if pair else x[i]
                key=dict(mode=mode,end=['step','quarter','half','1','2','3'][n],slot=name,
                         start_s=a*DT,end_s=b*DT)
                y=pick(delta(state))
                avg=pick(area(b)-area(a))/((b-a)*DT)
                states.append(dict(**key,**dict(zip('theta_deg q_rad_s h_m vx_m_s vz_m_s Gz_m'.split(),y)),
                                   theta_end_deg=pick(sample(state,b))[0],theta_mean_deg=avg[0]))
                start=len(detail)
                for l,label in enumerate(BODIES):
                    detail.append(dict(**key,body=label,**dict(zip('spinX spinUp spinZ orbitX orbitUp orbitZ'.split(),pick(db)[l]))))
                for c,axis in enumerate(AXES):
                    v={k:pick(x)[c] for k,x in j.items()}
                    closure.append(dict(**key,axis=axis,change=pick(h)[c],res=pick(res)[c],
                                        fixed_change=pick(fo)[c],fixed_res=pick(fr)[c],**v))
                    if not pair:
                        continue
                    g=groups(v)
                    src=dict(pair_abs=abs(pick(res)[c]),branches=abs(res[i-2,c])+abs(res[i-4,c]),
                             threeA=abs(res[0,c]),natA=abs(res[1,c]))
                    variants=[]
                    for ix,alt in enumerate(alts):
                        w={k:pick(x)[c] for k,x in alt.items()}
                        variants.append(groups(w))
                        dh=pick(delta(H,True)-h)[c] if ix==0 else 0.
                        df=w['net']-v['net']
                        diff=[abs(dh),abs(df),abs(dh-df)]+[abs(w[k]-v[k]) for k in w if k!='fixed']
                        diff.extend(abs(variants[-1][k]-g[k]) for k in g)
                        if c>=3 and ix==0:
                            err=abs(pick(delta(body,True)-db)[:,[c-3,c]])
                            diff.extend([err.max(),err[[2,4],0].sum(),err[:,1].sum()])
                        src[['endpoint','arm_time'][ix]]=max(diff)
                    u=max(src.values())
                    resolved,leader=decision(g,variants,u)
                    metrics=dict(**g,net=v["net"],change=pick(h)[c],wing_local=v["wing_local"],wing_arm=v["wing_arm"])
                    if c>=3:
                        spins=pick(db)[:,c-3]
                        orbits=pick(db)[:,c]
                        metrics.update(base_spin=spins[0],wings_spin=spins[[2,4]].sum(),orbit=orbits.sum())
                    small="|".join(k for k,x in metrics.items() if abs(x)<=3*u)
                    if c>=3:
                        for row in detail[start:]:
                            suffix=["X","Up","Z"][c-3]
                            for part in ("spin","orbit"):
                                field=part+suffix
                                if abs(row[field])<=3*u:
                                    row["unresolved"]=(row.get("unresolved","")+"|"+field).strip("|")
                    screen.append(dict(**key,axis=axis,**src,U=u,**metrics,unresolved=small,
                                       res=pick(res)[c],resolved=resolved,leader=leader))
    return {k:pd.DataFrame(v) for k,v in zip(['closure','bodies','state','screen'],[closure,detail,states,screen])}


def plot(state,H,body,W,edges):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(11,9),sharex=True,layout='constrained')
    x=np.arange(401)*DT
    for col,i in enumerate([4,5]):
        ax=axes[:,col]
        def pair(v):
            return v[:401,i]-v[:401,i-2]
        def change(v):
            return pair(v)-pair(v)[0]
        ax[0].set_title(NAMES[i]+' minus loaded',weight='bold')
        ax[0].plot(x,pair(state)[...,0],color='#154879')
        for k in ["wing","tail","drag","support"]:
            ax[1].plot(x,pair(integral(groups(W)[k]))[:,2],label=k)
        ax[1].plot(x,change(H)[:,2],'k--',label='dP')
        for k,v in groups(W).items():
            ax[2].plot(x,-1000*pair(integral(v))[:,4],label=k)
        ax[2].plot(x,-1000*change(H)[:,4],'k--',label='dH')
        for k,v in dict(base_spin=body[:,:,0,1],wing_spin=body[:,:,[2,4],1].sum(2),
                        orbit=body[:,:,:,4].sum(2),total=H[:,:,4]).items():
            ax[3].plot(x,-1000*change(v),label=k,ls='--' if k=='total' else '-')
        for j,y in enumerate(ax):
            y.axhline(0,color='.6',lw=.6,zorder=0)
            for e in edges[1:]:
                y.axvline(e*DT,color='.83',lw=.7,zorder=0)
            y.spines[['top','right']].set_visible(False)
            if col==0:
                y.set_ylabel(['Nose up (deg)','Vertical (N s)','External (mN m s)','Nose up H (mN m s)'][j])
            if j and col:
                y.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
        ax[-1].set_xlabel('Time since release (s)')
    fig.savefig(OUT/'history.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    data=archive()
    for k,v in windows(*data).items():
        v.to_csv(OUT/(k+'.csv'),index=False,float_format='%.10g')
    edges,state,H,_,body,W,_=data
    plot(state,H,body,W,edges)
