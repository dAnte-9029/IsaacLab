"""Offline checks on completed T03 files. No simulator or new motion labels."""
from measure import out,np,pd,metrics
from design import data,F,OUT
from index import c1
from decision import decide
import json


def replay(folder,branches):
    count=0
    for path in sorted((out/folder).glob('*meta.npz')):
        with np.load(path) as f:
            jobs=f['batch']
            tape=f['tape'][:len(jobs)]
        previous=None
        for v in branches:
            with np.load(str(path).replace('meta.npz',v+'.npz')) as f:
                z={k:f[k] for k in 'frequency phase governed joint joint_velocity history quat omega velocity'.split()}
            u=tape[:,30:].copy()
            if v=='0':
                u[:]=u[:,:1].copy()
            elif v=='M':
                u[:,:,1:]=u[:,:1,1:].copy()
            for j,(i,d,k,r,w,t) in enumerate(jobs):
                x=data[int(i)]
                np.testing.assert_allclose(tape[j,:,0],np.clip(F.at[d,'a']+F.at[d,'b']*x['u'][:,0],0,5))
                freq,gov,_=c1(F.loc[d].values,x['u'][None,:,0],np.array([x['seed']]),x['f'],v=='0')
                np.testing.assert_allclose(freq[0],z['frequency'][::8,j],atol=1e-4)
                np.testing.assert_allclose(gov[0],z['governed'][8::8,j],atol=1e-4)
                if previous:
                    a,b=previous
                    diff=np.flatnonzero((a[j]!=u[j]).any(1))
                    end=1+8*(diff[0] if len(diff) else 30)
                    for c in z:
                        np.testing.assert_array_equal(b[c][:end,j],z[c][:end,j])
                count+=1
            previous=u,z
    return count


if __name__=='__main__':
    s=pd.read_pickle(out/'summary')
    assert decide(s)==json.loads((out/'decision.json').read_text())
    assert replay('nm/fit','4')==188
    assert replay('transfer/eval','0M4')==564
    a=pd.read_pickle(out/'commands')
    b=pd.read_csv(OUT/'paired.csv',dtype={'pair':str})
    idx=['group','ms','wind','rud','pair','dense','metric']
    ref=b.query("ms==500 and tag=='G' and rud!=0 and group=='mixed'").set_index(idx)
    assert len(ref)>0
    match=a.set_index(idx).loc[ref.index]
    for k,v in [('D','gain'),('response','response'),('low','low'),('high','high')]:
        np.testing.assert_allclose(ref[k],match[v],atol=1e-7)
    print('OK',len(ref),'legacy contrasts, 752 native branches')
