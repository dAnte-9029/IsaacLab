"""Recheck just the selected slots, without rewriting any R01 arrays."""
from corrected import *
import prescribe
import archive as src
from unittest.mock import patch

def compare(path,**values):
    with np.load(str(path)+'.npz') as old:
        assert set(old.files)==set(values)
        for k,x in values.items():
            np.testing.assert_array_equal(x,old[k])

sel=src.pd.read_csv(src.check(src.private/'R01/selected.csv'),index_col=0)
locked=src.pd.read_pickle(src.check(base/'locked')).loc[sel.index]
assert len(sel)==6
for k in 'uid date key t start stop support origin'.split():
    assert (sel[k]==locked[k]).all()
for n,(i,row) in enumerate(locked.iterrows(),1):
    for w in 'tb':
        label=f'D{n}{w}'
        o,f,goals,*_=inputs(label)
        def match(idx,date,beta):
            p,j=str(o['prefix']),int(o['slot'])
            assert ('/nm/' in p)==beta
            path=Path(p+'meta.npz')
            with np.load(path if beta else src.check(path)) as z:
                assert list(z['batch'][j])==[str(idx),date,'0','0','Wbeta' if beta else 'Wt','N']
            return p,j
        with patch.object(src,'match',match),patch.object(np,'savez',compare):
            src.collect(n,i,row,w=='b')
        for h,mode in enumerate('NRS'):
            z=dict(np.load(work/(label+mode+'30.npz')))
            close(z['goal'],goals[h],atol=1e-12)
            args=[{k:z[k][:1] for k in ('quat','joint','joint_velocity','link_velocity','omega')},
                  goals[h,1:2],z['constraint'][:1],z['total'][:1]]
            raw=inverse(*args,None)[1]
            y=evaluate(z,np.zeros(3))
            current=np.c_[y['P'],y['H']][:1]
            err=np.arange(1,7)[None]*1e-5
            for last in [None,current-err]:
                a,b=inverse(*args,last)
                c,d=prescribe.inverse(*args,last,False)
                close(a,c,rtol=0,atol=0)
                close(b,d,rtol=0,atol=0)
                close(b,raw if last is None else raw-err,atol=1e-14,rtol=0)
print('preflight OK')
