"""Checks on stored results only. No new physics."""
from analysis import ranked,archive
from score import flight,clock
from worker import shift
from design import *
import torch

def logic():
    lim=dict(low=torch.full((3,),-.7105),high=torch.full((3,),.7105))
    raw,a=shift(np.array([[39.,-42.,-55.],[1.,3.,2.]]),4,lim)
    np.testing.assert_allclose(a[:,0]+a[:,1],[.7105,np.radians(5)])
    np.testing.assert_allclose(a[:,0]-a[:,1],np.radians([-38.,7.]))
    np.testing.assert_allclose(a[:,2],[-.7105,np.radians(2)])
    test=pd.DataFrame(dict(i=[1,2]*5,b=np.repeat([-4,-2,0,2,4],2),key='a',date='x',
                           fail=[False]*9+[True],pitch=[2,0,2,9,3,0,2,0,0,1]))
    assert ranked(test).b.tolist()==[-2,2,-4,0,4]
    test['pitch']=1.
    assert ranked(test).b.tolist()==[0,-2,2,-4,4]

def snapshots(mode):
    baseline={}
    for stage in (['fit'] if mode=='fit' else ['pilot','eval']):
        for (i,d,k,r,w,_,v),a,m in archive(stage):
            baseline[i,d,k,r,w]=m['tape']
    path=root/mode/('eval' if mode=='g' else 'fit')
    count=bad=0
    for p in path.glob('*meta.npz'):
        with np.load(p) as f: m=dict(f)
        with np.load(str(p).replace('meta.npz','start.npz')) as f: s=dict(f)
        n=len(m['batch'])
        count+=n
        bad+=m['preflags'][:,:n,[0,1,4,5,6]].any(axis=(0,2)).sum()
        np.testing.assert_allclose(s['u'][:n],m['tape'][:n,29],atol=1e-6)
        np.testing.assert_allclose(s['_joint_targets'][:n,2:],np.radians(m['raw'][:n,29,[2,0,1]].reshape(n,3)),atol=1e-6)
        np.testing.assert_allclose(s['joint'][:,[1,3]],np.c_[s['native_q'],-s['native_q']],atol=1e-6)
        np.testing.assert_allclose(s['jv'][:,[1,3]],np.c_[s['native_qd'],-s['native_qd']],atol=1e-6)
        for j,(i,d,k,r,w,b) in enumerate(m['batch']):
            old=baseline[int(i),d,int(k),int(r),w]
            np.testing.assert_allclose(m['tape'][j]-old,np.tile([0,np.radians(int(b)),0,0],(60,1)),atol=1e-12)
        for v in ('0M4' if mode=='g' else '4'):
            with np.load(str(p).replace('meta.npz',v+'.npz')) as f:
                np.testing.assert_array_equal(f['joint'][0],s['joint'][:n,[1,3,4,0,2]])
                np.testing.assert_array_equal(f['joint_velocity'][0],s['jv'][:n,[1,3,4,0,2]])
    print(mode,count,'warm failures',bad)
    assert count==dict(fit=720,nm=94,g=376)[mode] and not bad

def phase():
    out=[]
    for i,r in windows.iterrows():
        e=flight(r.key)['e']
        times=clock(e)
        assert times[0]<=r.H<r.t<=times[-1]
        c=np.interp([r.H,r.t],times,e.total_count)
        turn=(c[1]-c[0])/(4096*r.ratio)
        err=(data[i]['phi']-turn+.5)%1-.5
        out.append(dict(group=r.group,day=r.date,key=r.key,bias=err,mae=abs(err),age=r.extra_ms))
    a=pd.DataFrame(out)
    h=a.groupby(['group','day','key'])[['bias','mae','age']].mean().groupby(['group','day']).mean()
    save(h.join(a.groupby(['group','day']).mae.max().rename('maxAbs')).reset_index(),'phase')

def scores():
    s=pd.read_csv(tables/'summary.csv')
    t=pd.read_csv(OUT/'summary.csv')
    t=t[(t.pool=='ok')&(t.ms==500)&t.group.isin(windows.group)&((t.tag=='N')|((t.tag=='G')&(t.rud!=0)))]
    keys=['group','wind','rud','branch']
    for c in 'pitch parallel climb q roll yaw'.split():
        a=s[(s.ms==500)&(s.dense==0)&(s.metric==c)]
        j=a.merge(t,on=keys,validate='one_to_one')
        assert len(j)==52
        np.testing.assert_allclose(j.A,j['mae_'+c],atol=2e-6)

if __name__=='__main__':
    logic()
    for mode in ('fit','nm','g'): snapshots(mode)
    scores()
    phase()
