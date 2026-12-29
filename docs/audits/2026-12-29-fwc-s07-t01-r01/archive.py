"""Read only registered slots. Never import the C5 eager loaders."""
from pathlib import Path
import mmap
import os
import sys
import zipfile
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE/'recomputed' if os.environ.get('FWC_S07_OUTPUT')=='recomputed' else HERE
A = next(HERE.parent.glob('*fwc-s05-t01-r01'))
C = next(HERE.parent.glob('*fwc-s05-t03-r01'))
L = Path('logs/fwc_s05_t01')
BETA = Path('logs/fwc_s05_t03')
sys.path.insert(0, str(C))
from direction import scenario, R

def isolation():
    path = Path.home()/'Research/PteraSoftware/research/UVLM_S04_T01/private/R01/isolation.csv'
    with path.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as a:
        names = f.readline().strip().split(b',')
        assert names[1:2]+names[4:6]+names[-3:] == [
            b'Unnamed: 0',b'date',b'key',b'role',b'priorUse',b'locked']
        i = f.tell()
        while i<len(a):
            j = a.find(b'\n',i)
            if j<0: j=len(a)
            p=[i-1]
            for _ in range(6):
                p.append(a.find(b',',p[-1]+1,j))
            b=a.rfind(b',',i,j)
            e=a.rfind(b',',i,b)
            lock=a[b+1:j]
            assert lock in (b'True',b'False')
            yield (int(a[p[1]+1:p[2]]),a[p[4]+1:p[5]].decode(),int(a[p[5]+1:p[6]]),
                   a[a.rfind(b',',i,e)+1:e].decode(),lock==b'True')
            i=j+1

def allowed(index):
    excluded=set(index.loc[index.locked,'key'])
    return index[~index.key.isin(excluded)]

def batches(folder,pattern):
    for path in sorted(folder.glob(pattern+'_*meta.npz')):
        with np.load(path) as z:
            for j,(i,d,k,r,w,t) in enumerate(z['batch']):
                yield int(i),d,int(k),int(r),w,t,path,j

def counts(z):
    return len(z),z.key.nunique(),z.day.nunique()

def register():
    index=pd.DataFrame(isolation(),columns=['i','day','key','role','locked']).set_index('i')
    assert index.index.is_unique and index.locked.sum()==6
    assert set(index[index.locked].key)==set(index[index.role=='reserved'].key)
    assert index.groupby('key').role.nunique().max()==1
    safe=allowed(index)
    ids={i:d for i,d,k,r,w,t,p,j in batches(BETA/'nm/fit','b0') if w=='Wbeta'}
    z=index.loc[list(ids)].sort_index().sort_values('key',kind='stable').copy()
    assert len(z)==94 and z.day.to_dict()==ids
    assert sorted(z.day.unique())==['2026-09-'+d for d in '06 11 12 13 14 28'.split()]
    w=pd.read_csv(C/'winds.csv',usecols=['day','group','flight','wind']).query("wind=='Wt'")
    z['flight']=z.groupby('day').key.transform(lambda x:pd.factorize(x)[0]+1)
    assert np.array_equal(z[['day','flight']].values,w[['day','flight']].values)
    z['group']=w.group.values
    assert z.group.value_counts().to_dict()==dict(mixed=48,small=22,**{'diff+':12,'diff-':12})
    s=z[z.index.isin(safe.index)].copy()
    assert (s.role=='original').sum()==22
    assert z[z.role!='original'].group.value_counts()[['mixed','small']].tolist()==[37,14]
    for name,g in [('start',z),('safe',s),('discovery',s[s.role=='original']),('decision',s[s.role=='unused'])]:
        print(name,counts(g),{k:counts(v) for k,v in g.groupby('group')})
    return s

def metadata(s):
    # R01 pandas protocol 5, numeric C-contiguous blocks. Only scalar reads.
    with (L/'locked').open('rb') as f:
        def read(offset,n=8):
            return os.pread(f.fileno(),n,offset)
        n=10201
        for offset,size in [(5755253,n),(445395,n*12),(1629174,n*41),(5396564,n),(5662117,n)]:
            assert read(offset,9)==b'\x96'+(8*size).to_bytes(8,'little')
        assert read(5754178,3)==b'\x01t\x94' and read(5754397,7)==b'\x05ratio\x94'
        def scalar(offset,row,col=0,kind='<i8'):
            return np.frombuffer(read(offset+9+8*(row+col*n)),kind)[0]
        def lookup(i):
            lo,hi=0,n
            while lo<hi:
                mid=(lo+hi)//2
                if scalar(5755253,mid)<i: lo=mid+1
                else: hi=mid
            assert lo<n and scalar(5755253,lo)==i
            return lo
        for i,r in s.iterrows():
            j=lookup(i)
            assert scalar(445395,j,10)==r.key and scalar(5662117,j)>0
            for c,col in zip(['t','start','stop','support'],[2,3,5,6]):
                s.loc[i,c]=scalar(445395,j,col)
            s.loc[i,'ratio']=scalar(1629174,j,kind='<f8')
            s.loc[i,'phi']=scalar(5396564,j,kind='<f8')
    assert (s.stop-s.t==500000).all() and (s.start<=s.t-500000).all() and (s.support>=s.stop).all()
    assert s.sort_values(['key','t']).index.equals(s.index)
    assert s.ratio.gt(0).all() and s.phi.between(0,1).all()
    return s

if __name__=='__main__':
    s=metadata(register())
    print('A/B flight slots',len(s[(s.day=='2026-09-13')&(s.flight==4)]))
    print(s.query("role=='unused'").groupby(['day','group']).key.agg(['size','nunique']))

def slots(s):
    result={}
    maps=pd.read_csv(A/'maps.csv').set_index('day')
    for folder,prefix,wind in [(L/'pilot','b0','Wt'),(L/'eval','b0','Wt'),
                               (L/'eval','b1','Wt'),(BETA/'nm/fit','b0','Wbeta'),
                               (BETA/'transfer/eval','b0','Wbeta')]:
        for i,d,k,r,w,t,p,j in batches(folder,prefix):
            if i not in s.index or w!=wind or (t!='N' and (t!='G' or not r)): continue
            assert d==s.at[i,'day'] and k==(0 if t=='N' else maps.at[d,'best'])
            assert (i,w,r) not in result
            result[i,w,r]=(p,j)
    assert len(result)==len(s)*6
    return result

def slot(path,name,j,axis):
    # ZIP_STORED .npy, no buffered extraction of adjacent slots.
    with zipfile.ZipFile(path) as z, path.open('rb',buffering=0) as f:
        info=z.getinfo(name+'.npy')
        assert info.compress_type==0
        f.seek(info.header_offset+26)
        lengths=np.frombuffer(f.read(4),'<u2')
        f.seek(int(lengths.sum()),1)
        assert np.lib.format.read_magic(f)==(1,0)
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        assert not fortran and not dtype.hasobject
        data=np.memmap(path,dtype,mode='r',offset=f.tell(),shape=shape)
        return (data[:,j] if axis else data[j]).astype(float,copy=True)

grid=np.arange(241)/480
sign=np.array([1,-1,-1])
def branch(loc,v):
    p,j=loc
    path=p.with_name(p.name.replace('meta.npz',v+'.npz'))
    m={c:slot(p,c,j,0) for c in ('w','phi','tape')}
    a={c:slot(path,c,j,1) for c in 'omega euler link_velocity phase frequency flags'.split()}
    a['ang']=np.unwrap(a['euler']*sign,axis=0)
    a['p'],a['q'],a['r']=(a['omega']*sign).T
    a['vel']=a['link_velocity']*sign+m['w']
    a['turn']=np.unwrap(a['phase'])/(2*np.pi)
    assert len(a['q'])==241 and np.all(np.diff(a['turn'])>0)
    assert abs((a['turn'][0]-m['phi']+.5)%1-.5)<1e-5
    assert np.isfinite(np.c_[a['ang'],a['vel'],a['omega'],a['turn']]).all()
    return a|m

def interp(t,y,x):
    assert t[0]<=np.min(x) and t[-1]>=np.max(x)
    if y.ndim==1: return np.interp(x,t,y)
    return np.stack([np.interp(x,t,c) for c in y.T],axis=-1)

def cache(r,k,cols):
    # Project clock first. Read only the time slice and necessary brackets.
    path=Path('logs/t01_r03')/str(r.key)/(k+'.parquet')
    ts='timestamp_us'
    pub='availability_us' if k in 'ef' else ts
    clocks=pd.read_parquet(path,columns=list(dict.fromkeys([ts,pub,'timestamp_sample_us'])))
    src='timestamp_sample_us' if k in 'pqwef' and clocks.timestamp_sample_us.min()>0 else ts
    t=clocks[src].values
    assert np.all(np.diff(t)>0)
    lo=r.start if k in 'hpqwe' else t[max(0,t.searchsorted(r.t-500000,'right')-1)]
    hi=r.stop if k=='h' else t[min(len(t)-1,t.searchsorted(r.stop))]
    if r.day=='2026-09-13' and r.flight==4:
        assert max(hi,r.support)<98734722 or min(lo,r.start)>104517960
    z=pd.read_parquet(path,columns=list(dict.fromkeys([src,pub]+cols)),
                      filters=[(src,'>=',int(lo)),(src,'<=',int(hi))])
    return z[src].values,z[pub].values,z[cols].values.astype(float)

def prior(series,cut):
    t,p,y=series
    assert (np.diff(p)>=0).all()
    n=p.searchsorted(cut,'right')
    assert n and t[n-1]<=cut
    return t[:n],y[:n]

def cycle(h,pulse,et,enc):
    if len(h)!=2 or pulse[1]-pulse[0]!=1 or not 180000<=h[1]-h[0]<=450000: return
    if et[0]>h[0] or et[-1]<h[1]: return
    count=interp(et,enc,h)
    if abs(count[1]-count[0]-1)>.12: return
    u=np.linspace(*h,129)
    return u,interp(et,enc,u)-count[0]

def observe(r):
    cut=r.t
    data={k:cache(r,k,c.split()) for k,c in dict(
        p='vx vy vz',q='q[1] q[2] q[3] q[0]',w='xyz[0] xyz[1] xyz[2]',
        e='total_count',h='pulse_count',f='frequency_hz',m='control[0]').items()}
    hist={k:prior(data[k],cut) for k in 'pqwefm'}
    age=(cut-hist['q'][0][-1])/1000
    if not 0<=age<=30: return
    def values(k,past=False):
        t,y=hist[k] if past else data[k][::2]
        if k=='q': y=np.unwrap(R.from_quat(y).as_euler('xyz'),axis=0)
        return t,y
    t=cut+grid*1e6
    v,ang,w=[interp(*values(k),t) for k in 'pqw']
    h,_,p=data['h']
    e,_,enc=data['e']
    enc=enc[:,0]/(4096*r.ratio)
    future=h>=cut
    B=cycle(h[future][:2],p[future,0][:2],e,enc)
    if B: B=((B[0]-cut)/1e6,B[1])
    et,c=hist['e']
    c=c[:,0]/(4096*r.ratio)
    before=h<=cut
    a=h[before][-2:]
    H=cycle(a,p[before,0][-2:],et,c)
    past=None
    if H and hist['w'][0][0]<=a[0] and hist['w'][0][-1]>=a[1]:
        u,phase=H
        W=interp(*values('w',True),u)
        V=A=None
        if all(hist[k][0][0]<=a[0] and hist[k][0][-1]>=a[1] for k in 'pq'):
            V,A=[interp(*values(k,True),u) for k in 'pq']
        past=((u-cut)/1e6,phase,W[:,1],V,A)
    f=hist['f'][1][-1,0]
    last=h[h<=et[-1]][-1]
    phi=(c[-1]-interp(et,c,last)+f*(cut-et[-1])*1e-6)%1
    assert abs(phi-r.phi)<1e-7
    mt,mp,m=data['m']
    ix=mp.searchsorted(cut+np.arange(-30,30)*1e6/60,'right')-1
    assert ix.min()>=0
    return dict(ang=ang,vel=v,p=w[:,0],q=w[:,1],r=w[:,2],age=age,B=B,past=past,
                q0=hist['w'][1][-1,1],f=f,v0=hist['p'][1][-1],quat=hist['q'][1][-1],
                motor=m[ix,0])
