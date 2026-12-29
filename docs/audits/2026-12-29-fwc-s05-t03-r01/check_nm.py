from measure import out,L,windows,fields,measure,np,pd


def snapshots(directory):
    for path in sorted(directory.glob('*meta.npz')):
        with np.load(path) as f:
            m=dict(f)
        if len(m['tape'][0])!=60 or m['batch'][0,5]!='N':
            continue
        with np.load(str(path).replace('meta.npz','start.npz')) as f:
            s=dict(f)
        for j,(i,d,k,r,w,t) in enumerate(m['batch']):
            yield int(i),w,m,j,s,path


def check():
    base={i:(m['tape'][j],s,j) for stage in ('pilot','eval')
          for i,w,m,j,s,path in snapshots(L/stage)}
    assert len(base)==94
    result=[]
    previous=None
    maxima={}
    for i,w,m,j,s,path in snapshots(out/'nm/fit'):
        tape,ref,k=base[i]
        np.testing.assert_array_equal(tape,m['tape'][j])
        assert not m['preflags'][:,j,[0,1,4,5,6]].any()
        assert s.keys()==ref.keys()
        for c in s:
            if c in ['steps','common','t']:
                continue
            a,b=s[c][j].copy(),ref[c][k].copy()
            if c in ('joint','jv'):
                np.testing.assert_array_equal(a[[1,3]],b[[1,3]])
            if c=='root':
                # Sim slot origin and air-relative translational velocity vary.
                a,b=a[[3,4,5,6,10,11,12]],b[[3,4,5,6,10,11,12]]
            maxima[c]=max(maxima.get(c,0),np.max(abs(a.astype(float)-b)))
        if previous!=path:
            previous=path
            with np.load(str(path).replace('meta.npz','4.npz')) as f:
                batch={c:f[c] for c in (fields+' joint_velocity').split()}
        a={c:v[:,j] for c,v in batch.items()}
        np.testing.assert_array_equal(a['joint'][0],s['joint'][j,[1,3,4,0,2]])
        np.testing.assert_array_equal(a['joint_velocity'][0],s['jv'][j,[1,3,4,0,2]])
        np.testing.assert_allclose(s['joint'][j,[1,3]],np.array([1,-1])*s['native_q'][j],atol=1e-6)
        np.testing.assert_allclose(s['jv'][j,[1,3]],np.array([1,-1])*s['native_qd'][j],atol=1e-6)
        result.extend(measure(i,w,a,{'w':m['w'][j]}))
    print(maxima)
    z=pd.DataFrame(result)
    print(z.groupby(['wind','ms'])[['fail','leave']].sum())
    assert len(z)==564 and not z.duplicated(['i','wind','ms']).any()
    assert maxima.pop('jv')<.0002 and max(maxima.values())<1e-6
    z.to_pickle(out/'new')


if __name__=='__main__':
    check()
