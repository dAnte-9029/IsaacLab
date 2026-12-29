from archive import (A,L,register,metadata,slots,branch,observe,scenario,R,
                     grid,pd,np)
from readout import generate,score,avg,deg,trap

maps=pd.read_csv(A/'maps.csv').set_index('day')
cases=dict(zip('06 11 12 13 14 28'.split(),[228550,156185,None,74003,92661,134524]))
winds=['Wt','Wbeta']

def protection(x,y,n):
    V=x['vel']
    speed=np.linalg.norm(V,axis=1)
    front=R.from_euler('xyz',x['ang']).inv().apply(V)[:,0]
    f=x['frequency']
    leave=((abs(x['ang'][:,:2])*deg).max(axis=1)>25)|(abs(V[:,2])>2)|(speed<4)|(speed>12)|(front<3)|(f<2.5)|(f>5.5)
    def diff(x): return x[n]-x[0]
    v=R.from_quat(y['quat']).as_euler('xyz')[2]
    u,r,c=R.from_euler('z',v).inv().apply(diff(V-y['vel']))
    roll,_,yaw=diff(x['ang']-y['ang'])*deg
    return dict(forward=u,right=r,climb=-c,roll=roll,yaw=yaw,p=diff(x['p']-y['p']),
                r=diff(x['r']-y['r']),leave=leave[:n+1].any(),
                fail=x['flags'][:n,[0,1,4,5,6]].any())

def verify(z,loc):
    refs=[]
    for stage in ['pilot','eval']:
        ids=[i for i in z.i.unique() if loc[i,'Wt',0][0].parent.name==stage]
        filters=[('i','in',ids),('branch','==','M'),('tag','==','N')]
        flags=pd.read_parquet(L/(stage+'flags.parquet'),filters=filters,
                              columns=['i','qInt','qRMSE','fail','leave'])
        ends=pd.read_parquet(L/(stage+'end.parquet'),filters=filters+[('ms','==',500)],
                             columns=['i','q','pitch'])
        refs.append(flags.merge(ends,on='i',validate='1:1'))
    ref=pd.concat(refs).set_index('i')
    t=z.query("method=='G' and wind=='Wt' and span=='500'").set_index('i')
    ref=ref.loc[t.index]
    errors=np.abs(t[['Q','raw','delta','pitch']].values-ref[['qInt','qRMSE','q','pitch']].values*[deg,1,1,1])
    print('Wt max old difference',errors.max(0))
    assert errors.max()<1e-4
    assert (t.leave==ref.leave.notna()).all() and (t.fail==ref.fail.notna()).all()

def run():
    s=metadata(register())
    loc=slots(s)
    rows=[]
    commands=[]
    info=[]
    for r in s.itertuples():
        i=r.Index
        y=observe(r)
        assert y is not None
        wt=branch(loc[i,'Wt',0],'M')
        beta=branch(loc[i,'Wbeta',0],'4')
        w,rotation=scenario(dict(wind=wt['w'],p=y['v0'],q=y['quat']),'Wbeta')
        np.testing.assert_allclose(w,beta['w'],atol=1e-9)
        np.testing.assert_array_equal(wt['tape'],beta['tape'])
        np.testing.assert_array_equal(wt['turn'],beta['turn'])
        assert not np.ptp(wt['tape'][:,1:],axis=0).any()
        m=maps.loc[r.day]
        np.testing.assert_allclose(wt['tape'][:,0],np.clip(m.a+m.b*y['motor'],0,5),atol=1e-6)
        B=y['B']
        wait=round(B[0][0]*1e6) if B else None
        discovery=r.role=='original'
        case=discovery and r.group=='small' and wait==cases[r.day[-2:]]
        alpha=np.nan
        if y['past'] and y['past'][3] is not None:
            u,ph,q,V,A=y['past']
            air=R.from_euler('xyz',A).inv().apply(V-wt['w'])
            alpha=avg(u,np.arctan2(air[:,2],air[:,0]))*deg
        slip=np.angle((y['v0'][0]+1j*y['v0'][1])*np.exp(-1j*R.from_quat(y['quat']).as_euler('xyz')[2]))
        meta=dict(i=i,day=r.day[-2:],key=r.key,group=r.group,case=case,discovery=discovery,
                  history=bool(y['past']),beat=bool(B),phase=int(4*r.phi),freq=y['f'],
                  slip=int(np.sign(slip)),alpha=alpha,age=y['age'])
        info.append(meta)
        for wind,x in zip(winds,[wt,beta]):
            np.testing.assert_allclose(x['q'][0],y['q0'],atol=2e-6)
            np.testing.assert_allclose(x['vel'][0],y['v0'],atol=4e-6)
            np.testing.assert_allclose(x['frequency'][0],y['f'],atol=1e-6)
            assert abs(x['phi']-r.phi)<1e-8
            out,j=generate(x['q'],x['turn'],y['q0'],y['past'])
            for row in score(x,y,out,j):
                if row['method']=='G' and row['span'].isdigit():
                    row.update(protection(x,y,int(row['span'])*480//1000))
                rows.append(dict(meta,wind=wind,**row))
            if discovery: continue
            for rud in (-10,10):
                branches=[branch(loc[i,wind,rud],v) for v in '0M4']
                tape=branches[0]['tape'][30:]
                np.testing.assert_array_equal(tape[:,0],x['tape'][30:,0])
                for b in branches:
                    np.testing.assert_allclose(b['w'],x['w'],atol=1e-10)
                    assert not b['flags'][:,[0,1,4,5,6]].any()
                commands.extend(command(meta,wind,rud,branches,tape,y))
    df=pd.DataFrame(rows)
    verify(df,loc)
    assert not df.fail.dropna().any()
    assert sum(v['case'] for v in info)==6
    return df,pd.DataFrame(commands),pd.DataFrame(info)

def command(meta,wind,rud,branches,tape,y):
    outputs=[]
    for x in branches:
        out,_=generate(x['q'],x['turn'],y['q0'],y['past'])
        outputs.append(out)
    for a,b,channels,pair in [(0,1,[0],'0M'),(1,2,[1,2,3],'M4'),(0,2,list(range(4)),'04')]:
        change=np.flatnonzero((tape[:,channels]!=tape[0,channels]).any(axis=1))
        first=change[0]*8 if len(change) else 240
        np.testing.assert_array_equal(outputs[a]['G'][:first+1],outputs[b]['G'][:first+1])
        for ms in [100,200,500]:
            n=int(ms*480/1000)
            motion=(tape[:n//8]-tape[0])*[1,deg,deg,deg]
            motion[:,[c for c in range(4) if c not in channels]]=0
            peak=motion[np.abs(motion).argmax(0),np.arange(4)]
            params=dict(zip(['motor','common','diff','rudder'],peak))
            def measure(ix,k):
                x=branches[ix]
                q=outputs[ix][k]
                dt=x['ang'][:,1]-y['ang'][:,1]
                def integral(v): return deg*trap(v[:n+1],dx=1/480)
                return np.array([integral(q-y['q']),deg*(dt[n]-dt[0])+integral((q-x['q'])*np.cos(x['ang'][:,0])),
                                 q[n]-q[0]-y['q'][n]+y['q'][0]])
            for k in ['G','P','M']:
                A,B=measure(a,k),measure(b,k)
                resp=B-A
                if k=='G': base=resp
                pre=np.max(abs(outputs[a][k][:min(n,first)+1]-outputs[b][k][:min(n,first)+1]))
                row=dict(meta,wind=wind,rud=rud,pair=pair,ms=ms,method=k,pre=pre,**params)
                for j,c in enumerate(['Q','pitch','delta']):
                    row.update({c+'gain':abs(A[j])-abs(B[j]),c+'resp':resp[j],c+'mag':abs(resp[j]),
                                c+'reverse':float(resp[j]*base[j]<0),c+'end':abs(B[j])})
                yield row

if __name__=='__main__':
    from tables import export
    from checks import supplement,check_tables
    from archive import OUT
    OUT.mkdir(exist_ok=False)
    z,c,s=run()
    export(z,c,s)
    supplement(z,s)
    check_tables()
