from diagnose import *
import reduce as ledger
from replay import replay
from unittest.mock import patch

dest=Path(__file__).parent
def run():
    files=Files()
    with np.load(work/'pilot/start.npz') as old,np.load(work/'r02/start.npz') as new:
        assert set(old.files)==set(new.files)
        for k in old.files:
            np.testing.assert_array_equal(old[k],new[k])
    for field in "body ids mass com inertia actuators drive tau gravity geometry".split():
        assert json.loads((work/"r02/plant.json").read_text())[field]==meta[field]
    for n in range(1,7):
        for wind in 'tb':
            label=f'D{n}{wind}'
            key=dict(day=label[:2],wind='Wt' if wind=='t' else 'Wbeta')
            o,F,R,N,S=[dict(np.load(files/(label+k+'.npz'))) for k in ['D','F','R30','N30','S30']]
            ys=[measure(z,o) for z in [F,R,N,S]]
            snapshot_check(label,o)
            assert peak(ys[0]["eps"][:,:3])<.01 and peak(ys[0]["eps"][:,3:])<.002
            for mode,z,y in zip('RNS',[R,N,S],ys[1:]):
                tables['gates'].append(dict(**key,mode=mode,**limits(z,y,F,mode)))
                close(z['phase'],F['phase'],atol=1e-6)
                audit_inverse(key,z,mode,False)
                if label in ("D1t","D2t"):
                    previous=dict(np.load(work/(label+mode+"30.npz")))
                    audit_inverse(key,previous,mode,True)
                    for k in ["goal","constraint","decoded","phase","frequency","accel"]:
                        np.testing.assert_array_equal(z[k],previous[k])
            diagnose(dict(**key,mode='N'),N,F,ys[2],ys[0])
            diagnose(dict(**key,mode='S'),S,F,ys[3],ys[0])
            if label in ('D1t','D2t'):
                old=dict(np.load(work/(label+'N30.npz')))
                diagnose(dict(**key,mode='oldN'),old,F,measure(old,o),ys[0],True)
            with patch.object(ledger,'work',files),patch.object(ledger,'reference',lambda *args:None),patch.object(ledger,'clocks',lambda *args:None):
                ledger.process(n,wind)
            data=[replay(z,y,dict(**key,mode=mode)) for z,y,mode in zip([F,R,N,S],ys,'FRNS')]
            from components import compare
            compare(key,o,ys,data,[F,R,N,S])
    for name,rows in tables.items():
        df=pd.DataFrame(rows)
        if "gate" in df and name not in ("checks","controls"):
            df=df[df.gate.eq(1)&df.covered.eq(1)]
        df.to_csv(dest/(name+'.csv'),index=False,float_format='%.10g')
        if name=='validation':
            print(df.groupby(['mode','item']).max(numeric_only=True).to_string())
if __name__=='__main__':
    run()
